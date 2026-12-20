using System.Collections;
using System.Globalization;
using System.Numerics;
using System.Text;

namespace Laya;

/// <summary>One rewrite of a choice question's options: Python's <c>(name, order, relabel)</c> tuple of <c>make_variants</c>.</summary>
/// <param name="Name"><c>original</c>, <c>reversed</c>, <c>shuffle1</c>..., <c>letters</c>, <c>letters_reversed</c> or <c>letters_shuffle</c>.</param>
/// <param name="Order">The original labels in the order the variant shows them.</param>
/// <param name="Relabelled">Whether the options are shown as A, B, C... instead of their own labels.</param>
public sealed record OptionVariant(string Name, IReadOnlyList<string> Order, bool Relabelled);

/// <summary>
/// The reliability signal <see cref="OptionStabilityHook"/> adds to a choice answer. Python's <c>answer["reliability"]</c> dict,
/// field for field.
/// </summary>
/// <param name="Probes">The probes that ran for the question (<c>reorder</c>, <c>rename</c>); empty when none could.</param>
/// <param name="OptionLayout">The checkpoint's option layout, <c>sequential</c> or <c>parallel</c>.</param>
/// <param name="Decision"><c>ACCEPT</c>, <c>VERIFY</c> or <c>ESCALATE</c>; null when no probe ran or the hook has no <c>accept</c>.</param>
/// <param name="SoftStability">Mean probability the original's choice gets across the original and its variants, unrounded; null when no probe ran.</param>
/// <param name="Stability">Share of variants that kept the choice, rounded to 4 places; null when no probe ran.</param>
/// <param name="RenameStability">The same over the rename variants; null if none ran.</param>
/// <param name="ReorderStability">The same over the reorder variants; null if none ran.</param>
/// <param name="NVariants">How many questions were scored, the original included.</param>
/// <param name="DistinctChoices">The distinct choices, mapped back to the original labels, sorted by code point.</param>
/// <param name="VariantChoices">The choice of each variant by name, original first, mapped back to the original labels.</param>
/// <param name="VariantSupport">The probability each variant gave the original's choice, rounded to 4 places, by name.</param>
public sealed record ReliabilityInfo(
    IReadOnlyList<string> Probes,
    string OptionLayout,
    string? Decision,
    double? SoftStability,
    double? Stability,
    double? RenameStability,
    double? ReorderStability,
    int NVariants,
    IReadOnlyList<string> DistinctChoices,
    IReadOnlyList<KeyValuePair<string, string?>> VariantChoices,
    IReadOnlyList<KeyValuePair<string, double>> VariantSupport);

/// <summary>
/// Opt-in reliability signal by metamorphic probing of a choice question's options (#635): <c>OnPredictStart</c> adds reordered and
/// relabelled copies of every choice question to the same batch, and <c>OnPredictEnd</c> compares the answers and sets
/// <see cref="ChoiceAnswer.Reliability"/>. There are no extra forward passes beyond the extra rows. Ports Python's
/// <c>laya.hooks.OptionStabilityHook</c>, <c>make_variants</c>, <c>decide_reliability</c> and <c>calibrate_reliability</c>.
/// </summary>
/// <remarks>
/// <para>
/// The thresholds are required: a defaulted one reads as an engine recommendation, but the best cutoffs depend on the domain's error
/// tolerance, the option count and the calibration temperatures. Pass <see langword="null"/> for both to compute the stability numbers
/// with no <c>ACCEPT</c>/<c>VERIFY</c>/<c>ESCALATE</c> triage.
/// </para>
/// <para>
/// The ONNX runtime loads only sequential checkpoints, so the probes run reorder and rename. The variants are seeded from CPython's
/// <c>random.Random(zlib.crc32(...))</c>, ported exactly, so they are the ones Python picks; a state that is not text is seeded
/// with its Python <c>repr()</c>.
/// </para>
/// </remarks>
public sealed class OptionStabilityHook : BaseHook
{
    private const string Sep = "::rel";

    /// <summary>The variant names, in the order Python lists them.</summary>
    public static IReadOnlyList<string> AllVariants { get; } =
        ["reversed", "shuffle1", "shuffle2", "shuffle3", "letters", "letters_reversed", "letters_shuffle"];

    /// <summary>The variant presets: <c>full</c> (every variant, a null filter) and <c>fast</c>.</summary>
    public static IReadOnlyDictionary<string, IReadOnlyList<string>?> VariantPresets { get; } =
        new Dictionary<string, IReadOnlyList<string>?>(StringComparer.Ordinal)
        {
            ["full"] = null,
            ["fast"] = new[] { "reversed", "letters_reversed" },
        };

    private sealed record Step(string Name, string Key, Dictionary<string, string> Back, bool Rel);

    private sealed record Plan(string Layout, List<Step> Variants, List<string> ProbesRan);

    private readonly Lock _lock = new();
    private readonly Dictionary<string, Dictionary<string, Plan>> _plans = new(StringComparer.Ordinal);
    private readonly List<string>? _include;

    /// <summary>
    /// Build the hook. The checks and their texts are Python's, in Python's order: probes, shuffles, the option cap, variants,
    /// <paramref name="accept"/>, <paramref name="escalate"/>, then <paramref name="escalate"/> against <paramref name="accept"/>.
    /// </summary>
    /// <param name="accept">Soft stability at or above which the answer is accepted, in [0, 1.01]; null for no triage.</param>
    /// <param name="escalate">Soft stability below which the answer escalates, in [0, 1], not above <paramref name="accept"/>; null for none.</param>
    /// <param name="probes">Null or <c>"auto"</c> (by layout), <c>"reorder"</c>, <c>"rename"</c>, <c>"all"</c>, or a non-empty sequence of <c>"reorder"</c> / <c>"rename"</c>.</param>
    /// <param name="nShuffles">How many shuffled orders to try, 0 or more.</param>
    /// <param name="relabel">Whether to run the rename probes under the auto selection.</param>
    /// <param name="renameMaxOptions">Questions with more options than this are not renamed; at least 2.</param>
    /// <param name="variants">A preset name (<c>"full"</c>, <c>"fast"</c>), a non-empty sequence of <see cref="AllVariants"/> names to keep, or null for the default, <c>"full"</c> (every variant, which Python also spells <c>None</c>).</param>
    /// <param name="seed">A fixed seed text; by default the state's own text (its Python <c>repr()</c> if it is not text), or <c>"batch"</c> for several states.</param>
    /// <exception cref="ArgumentException">Any refusal; the message is Python's <c>ValueError</c> or <c>TypeError</c> text.</exception>
    public OptionStabilityHook(
        double? accept, double? escalate, object? probes = null, int nShuffles = 3, bool relabel = true,
        int renameMaxOptions = 20, object? variants = null, string? seed = null)
    {
        Probes = ResolveProbes(probes);

        if (nShuffles < 0)
            throw new ArgumentException($"n_shuffles must be a non-negative integer, got {nShuffles}");
        if (renameMaxOptions < 2)
            throw new ArgumentException($"rename_max_options must be an integer >= 2, got {renameMaxOptions}");

        NShuffles = nShuffles;
        Relabel = relabel;
        RenameMaxOptions = renameMaxOptions;
        Variants = variants ?? "full";
        _include = ResolveVariants(variants);

        if (accept is { } a)
        {
            // The range test is false for NaN and the infinities, so it also covers Python's isfinite check (de74c3c6).
            if (!(0.0 <= a && a <= 1.01))
                throw new ArgumentException($"accept must be a float in [0.0, 1.01], got {PythonFloat.Repr(a)}");
        }
        Accept = accept;

        if (escalate is { } e)
        {
            if (!(0.0 <= e && e <= 1.0))
                throw new ArgumentException($"escalate must be a float in [0.0, 1.0], got {PythonFloat.Repr(e)}");
        }
        Escalate = escalate;

        if (accept is { } hi && escalate is { } lo && lo > hi)
            throw new ArgumentException($"escalate ({PythonFloat.Repr(lo)}) must not be greater than accept ({PythonFloat.Repr(hi)})");

        Seed = seed;
    }

    /// <summary>The <c>accept</c> threshold, or null.</summary>
    public double? Accept { get; }

    /// <summary>The <c>escalate</c> threshold, or null.</summary>
    public double? Escalate { get; }

    /// <summary>The probes forced by the caller, deduplicated in order, or null for the layout's own choice.</summary>
    public IReadOnlyList<string>? Probes { get; }

    /// <summary>How many shuffled orders are tried.</summary>
    public int NShuffles { get; }

    /// <summary>Whether the rename probes run under the auto selection.</summary>
    public bool Relabel { get; }

    /// <summary>The most options a question can have and still be renamed.</summary>
    public int RenameMaxOptions { get; }

    /// <summary>The <c>variants</c> argument as given; <c>"full"</c> when it was null.</summary>
    public object? Variants { get; }

    /// <summary>The fixed seed text, or null.</summary>
    public string? Seed { get; }

    // Tests only: an agent config's raw option_layout, as Python's MockAgent holds it. The ONNX runtime loads sequential checkpoints only.
    internal string? LayoutOverride { get; set; }

    // Tests only: the variant names the caller asked to keep, null for every variant.
    internal IReadOnlyList<string>? Include => _include;

    // Tests only: how many runs hold a plan between their start and their end or error.
    internal int PendingRuns
    {
        get { lock (_lock) return _plans.Count; }
    }

    // ---------------------------------------------------------------------------------------------- argument checks

    private static string TypeName(object? value) => value switch
    {
        null => "NoneType",
        bool => "bool",
        sbyte or byte or short or ushort or int or uint or long or ulong or BigInteger => "int",
        float or double => "float",
        string => "str",
        IDictionary => "dict",
        IEnumerable => "list",
        _ => value.GetType().Name,
    };

    private static string ReprList(IEnumerable<object?> items) => "[" + string.Join(", ", items.Select(PythonFloat.Repr)) + "]";

    private static IReadOnlyList<string>? ResolveProbes(object? probes)
    {
        switch (probes)
        {
            case null:
                return null;
            case string text:
                return text switch
                {
                    "auto" => null,
                    "reorder" or "rename" => [text],
                    "all" => ["reorder", "rename"],
                    _ => throw new ArgumentException(
                        $"unknown probe type {PythonStr.Repr(text)}; choose from 'auto', 'reorder', 'rename', 'all'"),
                };
            case IEnumerable sequence and not IDictionary:
                var items = sequence.Cast<object?>().ToList();
                if (items.Count == 0)
                    throw new ArgumentException("probes list must not be empty; choose from 'reorder', 'rename'");
                var bad = items.Where(p => p is not string s || (s != "reorder" && s != "rename")).ToList();
                if (bad.Count > 0)
                    throw new ArgumentException($"unknown probe types {ReprList(bad)}; choose from 'reorder', 'rename'");
                return items.Cast<string>().Distinct(StringComparer.Ordinal).ToList();
            default:
                throw new ArgumentException($"probes must be a string or sequence of probe names, got {TypeName(probes)}");
        }
    }

    private static List<string>? ResolveVariants(object? variants)
    {
        switch (variants)
        {
            case null:
                return null;
            case string preset:
                if (!VariantPresets.TryGetValue(preset, out var kept))
                    throw new ArgumentException(
                        $"unknown variants preset {PythonStr.Repr(preset)}; use one of "
                        + ReprList(VariantPresets.Keys.OrderBy(k => k, StringComparer.Ordinal))
                        + " or a sequence from " + ReprList(AllVariants));
                return kept is null ? null : [.. kept];
            case IEnumerable sequence and not IDictionary:
                var names = sequence.Cast<object?>().ToList();
                var bad = names.Where(n => n is not string s || !AllVariants.Contains(s)).ToList();
                if (bad.Count > 0)
                    throw new ArgumentException($"unknown variant names {ReprList(bad)}; choose from {ReprList(AllVariants)}");
                if (names.Count == 0)
                    throw new ArgumentException("variants list is empty: nothing to compare the original against");
                return names.Cast<string>().ToList();
            default:
                throw new ArgumentException($"variants must be a string preset or sequence of names, got {TypeName(variants)}");
        }
    }

    // ---------------------------------------------------------------------------------------------- make_variants and the decisions

    /// <summary>
    /// Meaning-preserving rewrites of a choice question's option order and labels (#635). The first is always the original. Shuffles are
    /// seeded from the CRC-32 of <paramref name="seedKey"/> so the same input gives the same variants; a variant that repeats an
    /// earlier (order, relabel) pair is dropped, because scoring one rendering twice would inflate stability. Python's <c>make_variants</c>.
    /// </summary>
    /// <param name="labels">The option labels, in order.</param>
    /// <param name="seedKey">The text the shuffles are seeded from (UTF-8, then CRC-32).</param>
    /// <param name="nShuffles">How many shuffled orders to add when <paramref name="reorder"/> is set.</param>
    /// <param name="relabel">Add the A, B, C... variants (only when there are at most 26 options).</param>
    /// <param name="include">Keep only these variants (and the original); null keeps all.</param>
    /// <param name="reorder">Add the reversed and shuffled orders.</param>
    public static IReadOnlyList<OptionVariant> MakeVariants(
        IReadOnlyList<string> labels, string seedKey, int nShuffles = 3, bool relabel = true,
        IEnumerable<string>? include = null, bool reorder = true)
    {
        ArgumentNullException.ThrowIfNull(labels);
        ArgumentNullException.ThrowIfNull(seedKey);
        var original = labels.ToList();
        var rng = new PythonRandom(Crc32.Of(Utf8Strict(seedKey)));
        var cands = new List<OptionVariant> { new("original", original, false) };
        if (reorder)
        {
            cands.Add(new OptionVariant("reversed", Enumerable.Reverse(original).ToList(), false));
            for (var i = 0; i < nShuffles; i++)
            {
                var order = original.ToList();
                rng.Shuffle(order);
                cands.Add(new OptionVariant($"shuffle{i + 1}", order, false));
            }
        }
        if (relabel && original.Count <= 26)
        {
            cands.Add(new OptionVariant("letters", original, true));
            cands.Add(new OptionVariant("letters_reversed", Enumerable.Reverse(original).ToList(), true));
            var order = original.ToList();
            rng.Shuffle(order);
            cands.Add(new OptionVariant("letters_shuffle", order, true));
        }

        if (include is not null)
        {
            var wanted = new HashSet<string>(include, StringComparer.Ordinal);
            cands = cands.Where(c => c.Name == "original" || wanted.Contains(c.Name)).ToList();
        }

        var seen = new List<OptionVariant>();
        foreach (var cand in cands)
            if (!seen.Any(s => s.Relabelled == cand.Relabelled && s.Order.SequenceEqual(cand.Order, StringComparer.Ordinal)))
                seen.Add(cand);
        return seen;
    }

    // Python's str.encode("utf-8"): a lone surrogate raises UnicodeEncodeError, which reports the first run of them by code point position.
    private static byte[] Utf8Strict(string text)
    {
        int first = -1, last = -1, cp = 0;
        var firstUnit = '\0';
        for (var i = 0; i < text.Length; i++, cp++)
        {
            var c = text[i];
            var paired = char.IsHighSurrogate(c) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]);
            if (paired) i++;
            if (!paired && char.IsSurrogate(c))
            {
                if (first < 0) { first = cp; firstUnit = c; }
                last = cp;
            }
            else if (first >= 0) break;
        }
        if (first < 0) return Encoding.UTF8.GetBytes(text);
        var where = first == last
            ? $"character '\\u{(int)firstUnit:x4}' in position {first}"
            : $"characters in position {first}-{last}";
        throw new ArgumentException($"UnicodeEncodeError: 'utf-8' codec can't encode {where}: surrogates not allowed");
    }

    /// <summary>
    /// Classify a soft stability as <c>ACCEPT</c> (at or above <paramref name="accept"/>), <c>ESCALATE</c> (below <paramref name="escalate"/>)
    /// or <c>VERIFY</c>; null when <paramref name="accept"/> is null (uncalibrated, fail closed). Python's <c>decide_reliability</c>.
    /// </summary>
    public static string? DecideReliability(double softStability, double? accept, double? escalate = null)
    {
        if (accept is not { } cut) return null;
        if (softStability >= cut) return "ACCEPT";
        if (escalate is { } low && softStability < low) return "ESCALATE";
        return "VERIFY";
    }

    /// <summary>
    /// Pick (accept, escalate) thresholds from labelled evaluation examples (#635). <c>Accept</c> is the lowest cutoff where the answers
    /// at or above it reach <paramref name="targetAccuracy"/>, or 1.01 if none does; <c>Escalate</c> is the highest cutoff below
    /// <c>Accept</c> where the answers below it are at most <paramref name="maxEscalateAccuracy"/> accurate, else 0. Cutoffs are the
    /// supplied scores, unrounded, and equal scores are judged together. Python's <c>calibrate_reliability</c>.
    /// </summary>
    /// <exception cref="ArgumentException">Unequal or empty inputs, or a score or target outside [0, 1] or not finite, with Python's <c>ValueError</c> text.</exception>
    public static (double Accept, double Escalate) CalibrateReliability(
        IReadOnlyList<double> softScores, IReadOnlyList<bool> correct, double targetAccuracy = 0.90,
        double maxEscalateAccuracy = 1.0 / 3)
    {
        ArgumentNullException.ThrowIfNull(softScores);
        ArgumentNullException.ThrowIfNull(correct);
        if (softScores.Count != correct.Count)
            throw new ArgumentException("soft_scores and correct must have the same length");
        if (softScores.Count == 0)
            throw new ArgumentException("cannot calibrate reliability on empty scores/correct pairs");
        foreach (var (name, value) in new[] { ("target_accuracy", targetAccuracy), ("max_escalate_accuracy", maxEscalateAccuracy) })
            if (!(0.0 <= value && value <= 1.0))
                throw new ArgumentException($"{name} must be a finite number in [0, 1], got {PythonFloat.Repr(value)}");
        for (var i = 0; i < softScores.Count; i++)
            if (!(0.0 <= softScores[i] && softScores[i] <= 1.0))
                throw new ArgumentException($"soft_scores[{i}] must be a finite number in [0, 1], got {PythonFloat.Repr(softScores[i])}");

        // sorted(zip(scores, correct)): by score, then False before True; the sort is stable, as Python's is.
        var pairs = softScores.Select((s, i) => (Score: s, Ok: correct[i])).ToList();
        pairs = [.. pairs.OrderBy(p => p.Score).ThenBy(p => p.Ok)];
        var cuts = new List<double>();
        foreach (var (score, _) in pairs)
            if (cuts.Count == 0 || cuts[^1] != score) cuts.Add(score);

        var accept = 1.01;
        foreach (var t in cuts)
        {
            var kept = pairs.Where(p => p.Score >= t).ToList();
            if (kept.Count > 0 && (double)kept.Count(p => p.Ok) / kept.Count >= targetAccuracy)
            {
                accept = t;
                break;
            }
        }

        var escalate = 0.0;
        foreach (var t in cuts)
        {
            if (t >= accept) break;
            var below = pairs.Where(p => p.Score < t).ToList();
            if (below.Count > 0 && (double)below.Count(p => p.Ok) / below.Count <= maxEscalateAccuracy)
                escalate = t;
        }
        return (accept, escalate);
    }

    // ---------------------------------------------------------------------------------------------- the hook

    // Python's _seed_of: text as it is, anything else by repr().
    private static string SeedOf(object? state) => state as string ?? PyRepr(state);

    // Python's repr() of the value a state stands for, by the type dispatch PythonJson uses to serialize a state: every integer width,
    // float, double and decimal, any dictionary or sequence of pairs, any list, array or tuple. Anything else is its text, as str().
    internal static string PyRepr(object? value)
    {
        switch (value)
        {
            case null: return "None";
            case bool b: return b ? "True" : "False";
            case string s: return PythonStr.Repr(s);
            case sbyte or byte or short or ushort or int or uint or long or ulong or BigInteger:
                return Convert.ToString(value, CultureInfo.InvariantCulture)!;
            case double d: return PythonFloat.Repr(d);
            case float f: return PythonFloat.Repr((double)f);
            case decimal m: return PythonFloat.Repr((double)m);
            case IEnumerable<KeyValuePair<string, object?>> pairsOfObjects:
                return "{" + string.Join(", ", pairsOfObjects.Select(e => PyRepr(e.Key) + ": " + PyRepr(e.Value))) + "}";
            case IDictionary dict:
            {
                var entries = new List<string>();
                var walk = dict.GetEnumerator();
                while (walk.MoveNext()) entries.Add(PyRepr(walk.Key) + ": " + PyRepr(walk.Value));
                return "{" + string.Join(", ", entries) + "}";
            }
            case IEnumerable seq and not IList:
                var pairs = KeyValueEntries(seq);
                if (pairs is not null) return "{" + string.Join(", ", pairs.Select(e => PyRepr(e.Key) + ": " + PyRepr(e.Value))) + "}";
                break;
            case IList list:
                return "[" + string.Join(", ", list.Cast<object?>().Select(PyRepr)) + "]";
            case System.Runtime.CompilerServices.ITuple tuple:
                return "[" + string.Join(", ", Enumerable.Range(0, tuple.Length).Select(i => PyRepr(tuple[i]))) + "]";
        }
        return PythonStr.Repr(value is IFormattable fmt ? fmt.ToString(null, CultureInfo.InvariantCulture) : value.ToString() ?? "");
    }

    // The entries of any IEnumerable<KeyValuePair<string, T>>, or null when the sequence is not one.
    private static List<(object? Key, object? Value)>? KeyValueEntries(IEnumerable seq)
    {
        var isPairs = seq.GetType().GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IEnumerable<>)
            && i.GetGenericArguments()[0] is { IsGenericType: true } e && e.GetGenericTypeDefinition() == typeof(KeyValuePair<,>)
            && e.GetGenericArguments()[0] == typeof(string));
        if (!isPairs) return null;
        var entries = new List<(object?, object?)>();
        foreach (var item in seq)
        {
            var type = item!.GetType();
            entries.Add((type.GetProperty("Key")!.GetValue(item), type.GetProperty("Value")!.GetValue(item)));
        }
        return entries;
    }

    private string DetectLayout()
    {
        if (LayoutOverride is { } raw)
        {
            var val = PythonStr.Lower(PythonStr.Strip(raw));
            if (val is "parallel" or "sequential") return val;
            WarnOnce.WarnAt("OptionStabilityHook.DetectLayout",
                $"laya: unknown option_layout {PythonStr.Repr(raw)} in agent config; defaulting to 'sequential'");
        }
        return "sequential";
    }

    private static bool HasSemanticDescription(object? value) =>
        value switch
        {
            null => false,
            string s => s.Length != 0 && PythonStr.Strip(s).Length != 0,
            _ => true,
        };

    // Python's `==` on the values a description can hold: numbers compare by value (True == 1 == 1.0), sequences element-wise, mappings by content.
    private static bool PyEq(object? a, object? b)
    {
        // PyObject_RichCompareBool: the same object is equal to itself, NaN included.
        if (ReferenceEquals(a, b)) return true;
        if (a is null || b is null) return a is null && b is null;
        if (a is string sa) return b is string sb && string.Equals(sa, sb, StringComparison.Ordinal);
        if (b is string) return false;
        var aNum = PythonFloat.TryConvert(a, out var da) && a is not IEnumerable;
        var bNum = PythonFloat.TryConvert(b, out var db) && b is not IEnumerable;
        if (aNum || bNum)
        {
            if (!(aNum && bNum)) return false;
            // Python compares an int with an int or a float exactly, never through a rounded double.
            var aInt = IsPyInt(a);
            var bInt = IsPyInt(b);
            if (aInt && bInt) return ToBig(a) == ToBig(b);
            if (aInt) return double.IsFinite(db) && Math.Floor(db) == db && new BigInteger(db) == ToBig(a);
            if (bInt) return double.IsFinite(da) && Math.Floor(da) == da && new BigInteger(da) == ToBig(b);
            return da == db;
        }
        if (a is IReadOnlyList<object?> la)
            return b is IReadOnlyList<object?> lb && la.Count == lb.Count && la.Zip(lb).All(p => PyEq(p.First, p.Second));
        if (a is IEnumerable<KeyValuePair<string, object?>> ma)
        {
            if (b is not IEnumerable<KeyValuePair<string, object?>> mb) return false;
            var left = ma.ToList();
            var right = mb.ToList();
            return left.Count == right.Count
                && left.All(l => right.Any(r => string.Equals(l.Key, r.Key, StringComparison.Ordinal) && PyEq(l.Value, r.Value)));
        }
        return a.Equals(b);
    }

    private static bool IsPyInt(object value) =>
        value is bool or BigInteger or sbyte or byte or short or ushort or int or uint or long or ulong or nint or nuint;

    private static BigInteger ToBig(object value) => value switch
    {
        bool b => b ? BigInteger.One : BigInteger.Zero,
        BigInteger big => big,
        sbyte v => v, byte v => v, short v => v, ushort v => v,
        int i => i, uint v => v,
        long l => l, ulong v => v,
        nint v => v, nuint v => v,
        _ => BigInteger.Zero,
    };

    // Python's _rendered_options on a dict criteria: the (key, description) sequence, which is order-sensitive.
    private static bool SameRendering(IReadOnlyList<KeyValuePair<string, object?>> a, IReadOnlyList<KeyValuePair<string, object?>> b) =>
        a.Count == b.Count && a.Zip(b).All(p => string.Equals(p.First.Key, p.Second.Key, StringComparison.Ordinal) && PyEq(p.First.Value, p.Second.Value));

    private static (ChoiceQuestion Question, Dictionary<string, string> Back) VariantQuestion(ChoiceQuestion q, IReadOnlyList<string> order, bool relabel)
    {
        var crit = q.Options.ToDictionary(o => o.Key, o => o.Value, StringComparer.Ordinal);
        var shown = relabel ? Enumerable.Range(0, order.Count).Select(i => ((char)('A' + i)).ToString()).ToList() : [.. order];
        var options = new List<KeyValuePair<string, object?>>();
        var back = new Dictionary<string, string>(StringComparer.Ordinal);
        for (var i = 0; i < order.Count; i++)
        {
            var orig = order[i];
            // An option with no semantic description keeps its label as the description, so the model still reads the text under letters (#1285).
            var description = relabel && !HasSemanticDescription(crit[orig]) ? orig : crit[orig];
            options.Add(new KeyValuePair<string, object?>(shown[i], description));
            back[shown[i]] = orig;
        }
        return (new ChoiceQuestion(q.Instructions, options), back);
    }

    /// <inheritdoc/>
    public override void OnPredictStart(PredictContext ctx)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        if (ctx.Questions is null || ctx.Questions.Count == 0) return;

        foreach (var qid in ctx.Questions.Ids)
            if (qid.Contains(Sep, StringComparison.Ordinal))
                throw new ArgumentException($"question id {PythonStr.Repr(qid)} must not contain {PythonStr.Repr(Sep)}");

        var layout = DetectLayout();
        HashSet<string> configured;
        if (Probes is not null) configured = [.. Probes];
        else if (layout == "parallel")
            // Reordering cannot change a parallel layout's answer, so only rename probes carry information.
            configured = Relabel ? ["rename"] : [];
        else
        {
            configured = ["reorder"];
            if (Relabel) configured.Add("rename");
        }

        var states = ctx.States;
        var baseSeed = Seed ?? (states is { Count: 1 } ? SeedOf(states[0]) : "batch");

        var plan = new Dictionary<string, Plan>(StringComparer.Ordinal);
        var added = new List<KeyValuePair<string, Question>>();

        foreach (var (qid, question) in ctx.Questions)
        {
            if (question is not ChoiceQuestion q) continue;
            var labels = q.Labels;
            if (labels.Count < 2)
            {
                plan[qid] = new Plan(layout, [new Step("original", qid, Identity(labels), false)], []);
                continue;
            }

            var canReorder = configured.Contains("reorder");
            var canRename = configured.Contains("rename") && labels.Count <= RenameMaxOptions;
            if (!canReorder && !canRename)
            {
                plan[qid] = new Plan(layout, [new Step("original", qid, Identity(labels), false)], []);
                continue;
            }

            var variants = MakeVariants(labels, $"{baseSeed}|{qid}", NShuffles, canRename, _include, canReorder);
            var steps = new List<Step> { new("original", qid, Identity(labels), false) };
            var rendered = new List<IReadOnlyList<KeyValuePair<string, object?>>> { q.Options };

            for (var i = 1; i < variants.Count; i++)
            {
                var variant = variants[i];
                var (vq, back) = VariantQuestion(q, variant.Order, variant.Relabelled);
                // A rename probe can render exactly the question the model already saw (option keys already A, B, ...); scoring it
                // again would count the original twice in soft_stability, so it is dropped (#1493). Its number is not reused.
                if (rendered.Any(r => SameRendering(r, vq.Options))) continue;
                rendered.Add(vq.Options);
                var key = $"{qid}{Sep}{i}";
                added.Add(new KeyValuePair<string, Question>(key, vq));
                steps.Add(new Step(variant.Name, key, back, variant.Relabelled));
            }

            var probesRan = new List<string>();
            if (steps.Skip(1).Any(s => !s.Rel)) probesRan.Add("reorder");
            if (steps.Skip(1).Any(s => s.Rel)) probesRan.Add("rename");
            plan[qid] = new Plan(layout, steps, probesRan);
        }

        if (plan.Count == 0) return;
        var questions = new QuestionSet(ctx.Questions);
        foreach (var (key, vq) in added) questions.Add(key, vq);
        ctx.Questions = questions;
        lock (_lock) _plans[ctx.RunId] = plan;
    }

    private static Dictionary<string, string> Identity(IEnumerable<string> labels) =>
        labels.ToDictionary(l => l, l => l, StringComparer.Ordinal);

    // Python's sorted() on str: by code point, where a lone surrogate is a code point of its own, and only a valid pair is one astral character.
    private static int CompareCodePoints(string a, string b)
    {
        int i = 0, j = 0;
        while (i < a.Length && j < b.Length)
        {
            var x = PointAt(a, ref i);
            var y = PointAt(b, ref j);
            if (x != y) return x < y ? -1 : 1;
        }
        return i < a.Length ? 1 : j < b.Length ? -1 : 0;
    }

    private static int PointAt(string text, ref int index)
    {
        var c = text[index++];
        if (char.IsHighSurrogate(c) && index < text.Length && char.IsLowSurrogate(text[index]))
            return char.ConvertToUtf32(c, text[index++]);
        return c;
    }

    // Python's sorted({c for c in choices}) over the distinct labels.
    internal static List<string> SortedDistinct(IEnumerable<string> labels)
    {
        var distinct = labels.Distinct(StringComparer.Ordinal).ToList();
        distinct.Sort(CompareCodePoints);
        return distinct;
    }

    private sealed record Seen(string Name, string? Choice, Dictionary<string, double> Probs, bool Rel);

    /// <inheritdoc/>
    public override void OnPredictEnd(PredictContext ctx)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        Dictionary<string, Plan>? plan;
        lock (_lock)
        {
            _plans.Remove(ctx.RunId, out plan);
        }
        if (plan is null || plan.Count == 0 || ctx.Results is null || ctx.Results.Count == 0) return;

        var rewritten = new List<LayaResult>(ctx.Results.Count);
        foreach (var res in ctx.Results)
        {
            var answers = res.Answers.ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);
            var variantKeys = new HashSet<string>(StringComparer.Ordinal);

            foreach (var (qid, qPlan) in plan)
            {
                var variants = qPlan.Variants;
                foreach (var step in variants.Skip(1)) variantKeys.Add(step.Key);

                if (!answers.TryGetValue(qid, out var found) || found is not ChoiceAnswer ans) continue;
                var choice = ans.Choice;
                if (!variants.All(v => answers.ContainsKey(v.Key))) continue;

                var seen = new List<Seen>();
                foreach (var step in variants)
                {
                    var probs = new Dictionary<string, double>(StringComparer.Ordinal);
                    string? vChoice = null;
                    if (answers[step.Key] is ChoiceAnswer a)
                    {
                        foreach (var (label, p) in a.Probabilities)
                            probs[step.Back.GetValueOrDefault(label, label)] = p;
                        vChoice = a.Choice;
                    }
                    var mapped = vChoice is null ? null : step.Back.GetValueOrDefault(vChoice, vChoice);
                    seen.Add(new Seen(step.Name, mapped, probs, step.Rel));
                }

                var others = seen.Skip(1).ToList();
                var distinct = SortedDistinct(seen.Where(s => s.Choice is not null).Select(s => s.Choice!));
                var choices = seen.Select(s => new KeyValuePair<string, string?>(s.Name, s.Choice)).ToList();
                var support = seen.Select(s => new KeyValuePair<string, double>(
                    s.Name, Calibration.Round4(s.Probs.GetValueOrDefault(choice, 0.0)))).ToList();

                if (others.Count == 0 || qPlan.ProbesRan.Count == 0)
                {
                    // No probe ran: None signals, so a caller does not gate on an unprobed question (#635).
                    answers[qid] = ans.WithReliability(new ReliabilityInfo([], qPlan.Layout, null, null, null, null, null,
                        seen.Count, distinct, choices, support));
                    continue;
                }

                var reorderItems = others.Where(s => !s.Rel).ToList();
                var renameItems = others.Where(s => s.Rel).ToList();
                var stability = (double)others.Count(s => s.Choice == choice) / others.Count;
                var soft = PythonSum.Sum(seen.Select(s => s.Probs.GetValueOrDefault(choice, 0.0))) / seen.Count;
                double? reorderStab = reorderItems.Count > 0 ? (double)reorderItems.Count(s => s.Choice == choice) / reorderItems.Count : null;
                double? renameStab = renameItems.Count > 0 ? (double)renameItems.Count(s => s.Choice == choice) / renameItems.Count : null;

                answers[qid] = ans.WithReliability(new ReliabilityInfo(
                    [.. qPlan.ProbesRan], qPlan.Layout, DecideReliability(soft, Accept, Escalate), soft,
                    Calibration.Round4(stability), renameStab is { } rn ? Calibration.Round4(rn) : null,
                    reorderStab is { } ro ? Calibration.Round4(ro) : null, seen.Count, distinct, choices, support));
            }

            foreach (var key in variantKeys) answers.Remove(key);
            var order = res.Ids.Where(id => !variantKeys.Contains(id)).ToList();

            var usage = res.Usage;
            if (usage.TruncatedQuestions is { } truncated)
                usage = usage with { TruncatedQuestions = truncated.Where(q => !q.Contains(Sep, StringComparison.Ordinal)).ToList() };
            if (usage.Options is { } options)
                usage = usage with
                {
                    Options = options.Where(p => !p.Key.Contains(Sep, StringComparison.Ordinal))
                        .ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal),
                };
            rewritten.Add(res.WithAnswers(order, answers, usage));
        }
        ctx.Results = rewritten;
    }

    /// <inheritdoc/>
    public override void OnError(PredictContext ctx)
    {
        ArgumentNullException.ThrowIfNull(ctx);
        lock (_lock) _plans.Remove(ctx.RunId);
    }
}
