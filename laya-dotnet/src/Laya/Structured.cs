using System.Globalization;
using System.Numerics;
using System.Text.Json.Nodes;

namespace Laya;

/// <summary>
/// A JSON schema that cannot be expressed as Laya questions; the message names the path. Python's
/// <c>SchemaError</c> (<c>laya/structured.py</c>), a <c>ValueError</c> there and an <see cref="ArgumentException"/> here, as
/// elsewhere in this SDK.
/// </summary>
public sealed class LayaSchemaException : ArgumentException
{
    /// <summary>A schema error with Python's text.</summary>
    public LayaSchemaException(string message) : base(message)
    {
    }
}

/// <summary>
/// Schema-driven decisions: turn a JSON schema into Laya questions and Laya answers back into the schema's values. Ports
/// Python's <c>laya.structured</c> for JSON schemas. The typed-model helpers (<c>questions_from_pydantic</c>,
/// <c>answer_to_pydantic</c>) are Python-only: there is no pydantic here, so pass the JSON schema itself.
/// </summary>
/// <remarks>
/// The mapping is a documented subset: an object of properties, each an enum choice, a boolean, or a bounded integer
/// scale. Anything that cannot be answered from a fixed option set (free strings, arrays, nested objects) is rejected
/// with a <see cref="LayaSchemaException"/> that names the path. A schema is read the way Python's <c>json.loads</c>
/// reads one: an integer literal is an integer and a literal with a fraction or exponent is a float, which decides both
/// the choice labels (<c>str(v)</c>: <c>1.0</c>, <c>1e+16</c>) and whether a bound is an integer.
/// </remarks>
public static class LayaStructured
{
    /// <summary>Most properties a schema may have (Python <c>MAX_PROPERTIES</c>).</summary>
    public const int MaxProperties = 32;

    /// <summary>Most options an enum may have (Python <c>MAX_OPTIONS</c>).</summary>
    public const int MaxOptions = 32;

    /// <summary>Most levels a score scale may have (Python <c>MAX_SCORE_LEVELS</c>).</summary>
    public const int MaxScoreLevels = 10;

    /// <summary>
    /// Turn a JSON schema into Laya questions, one per property, in property order (Python
    /// <c>questions_from_json_schema</c>).
    /// </summary>
    /// <exception cref="LayaSchemaException">The schema is outside the supported subset; the message names the path.</exception>
    public static QuestionSet QuestionsFromJsonSchema(JsonNode? schema)
    {
        var questions = new QuestionSet();
        foreach (var field in SchemaPlanner.Plan(SchemaPlanner.FromNode(schema)))
            questions.Add(field.Name, field.Question);
        return questions;
    }

    /// <summary>
    /// Project Laya answers onto the schema's values (Python <c>answers_to_json</c>): a choice becomes the enum's own JSON
    /// value, a score the integer level (the argmax of its probabilities, first wins, plus the schema's minimum), a
    /// noul a boolean (<c>&gt;= 0.5</c>), and an answer flagged <see cref="Answer.LowConfidence"/> <see langword="null"/>.
    /// A field without an answer is left out. Values come back in property order.
    /// </summary>
    /// <exception cref="LayaSchemaException">The schema is outside the supported subset.</exception>
    public static JsonObject AnswersToJson(IReadOnlyDictionary<string, Answer> answers, JsonNode? schema)
    {
        ArgumentNullException.ThrowIfNull(answers);
        return SchemaPlanner.Project(answers, SchemaPlanner.Plan(SchemaPlanner.FromNode(schema)));
    }

    /// <summary><see cref="AnswersToJson(IReadOnlyDictionary{string, Answer}, JsonNode)"/> over a prediction's answers.</summary>
    public static JsonObject AnswersToJson(LayaResult result, JsonNode? schema)
    {
        ArgumentNullException.ThrowIfNull(result);
        return AnswersToJson(Decisions.AnswerMap(result), schema);
    }
}

/// <summary>One planned property of a schema: Python's <c>_Field</c>.</summary>
internal sealed class SchemaField(string name, QuestionType kind, Question question)
{
    internal string Name { get; } = name;

    /// <summary>Choice, score or noul.</summary>
    internal QuestionType Kind { get; } = kind;

    internal Question Question { get; } = question;

    /// <summary>Choice: each option's label (<c>str(v)</c>) and the JSON value it stands for.</summary>
    internal List<(string Label, object? Value)> Options { get; } = [];

    /// <summary>Score: the value of level 0.</summary>
    internal BigInteger? Minimum { get; init; }

    /// <summary>Score: how many levels the question has (<c>len(question["criteria"])</c>).</summary>
    internal int Levels { get; init; }
}

/// <summary>
/// Python's schema planning (<c>laya/structured.py</c> <c>_field</c> and friends), over the value tree Python's
/// <c>json.loads</c> produces (<see cref="PythonJsonReader"/>): <c>long</c> / <c>BigInteger</c>, <c>double</c>, <c>string</c>,
/// <c>bool</c>, <see langword="null"/>, <c>List&lt;object?&gt;</c> and <c>OrderedDictionary&lt;string, object?&gt;</c>.
/// </summary>
internal static class SchemaPlanner
{
    private static readonly (string Prefix, string Key)[] LocalRefs = [("#/$defs/", "$defs"), ("#/definitions/", "definitions")];

    /// <summary>
    /// A JSON node as the Python value it would load as. A number is an int when its text has no fraction or exponent,
    /// else a float, as <c>json.loads</c> splits them.
    /// </summary>
    internal static object? FromNode(JsonNode? node)
    {
        switch (node)
        {
            case null:
                return null;
            case JsonObject obj:
                var map = new OrderedDictionary<string, object?>(StringComparer.Ordinal);
                foreach (var (key, value) in obj) map[key] = FromNode(value);
                return map;
            case JsonArray array:
                var list = new List<object?>(array.Count);
                foreach (var item in array) list.Add(FromNode(item));
                return list;
            case JsonValue value:
                return FromValue(value);
            default:
                throw new ArgumentException($"unsupported JSON node {node.GetType().Name}");
        }
    }

    private static object? FromValue(JsonValue value)
    {
        switch (value.GetValueKind())
        {
            case System.Text.Json.JsonValueKind.String: return value.GetValue<string>();
            case System.Text.Json.JsonValueKind.True: return true;
            case System.Text.Json.JsonValueKind.False: return false;
            case System.Text.Json.JsonValueKind.Null: return null;
        }
        if (value.TryGetValue<System.Text.Json.JsonElement>(out var element))
            return NumberFromText(element.GetRawText());
        if (value.TryGetValue<long>(out var l)) return l;
        if (value.TryGetValue<int>(out var i)) return (long)i;
        if (value.TryGetValue<short>(out var s)) return (long)s;
        if (value.TryGetValue<byte>(out var b)) return (long)b;
        if (value.TryGetValue<ulong>(out var ul)) return ul <= long.MaxValue ? (object)(long)ul : new BigInteger(ul);
        if (value.TryGetValue<uint>(out var ui)) return (long)ui;
        if (value.TryGetValue<double>(out var d)) return d;
        if (value.TryGetValue<float>(out var f)) return (double)f;
        if (value.TryGetValue<decimal>(out var m)) return (double)m;
        throw new ArgumentException($"unsupported JSON number {value.ToJsonString()}");
    }

    private static object NumberFromText(string raw)
    {
        if (raw.AsSpan().IndexOfAny('.', 'e', 'E') >= 0)
            return double.Parse(raw, NumberStyles.Float, CultureInfo.InvariantCulture);
        return long.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var l)
            ? (object)l   // not a bare `l`: the conditional would widen it to BigInteger
            : BigInteger.Parse(raw, CultureInfo.InvariantCulture);
    }

    /// <summary>The JSON node for a Python value (the inverse of <see cref="FromNode"/>); a float is written as Python's <c>repr</c>.</summary>
    internal static JsonNode? ToNode(object? value) => value switch
    {
        null => null,
        bool b => JsonValue.Create(b),
        string s => JsonValue.Create(s),
        long l => JsonValue.Create(l),
        BigInteger big => JsonNode.Parse(big.ToString(CultureInfo.InvariantCulture)),
        double d when double.IsFinite(d) => JsonNode.Parse(PythonJson.Repr(d)),
        double d => JsonValue.Create(d),
        List<object?> list => new JsonArray([.. list.Select(ToNode)]),
        IEnumerable<KeyValuePair<string, object?>> map => ToObject(map),
        _ => throw new ArgumentException($"not a JSON value: {value.GetType().Name}"),
    };

    private static JsonObject ToObject(IEnumerable<KeyValuePair<string, object?>> map)
    {
        var obj = new JsonObject();
        foreach (var (key, value) in map) obj[key] = ToNode(value);
        return obj;
    }

    // ── Python's truthiness and equality, for the values a JSON document holds ───

    private static bool Truthy(object? value) => value switch
    {
        null => false,
        bool b => b,
        long l => l != 0,
        BigInteger big => !big.IsZero,
        double d => d != 0.0,
        string s => s.Length > 0,
        List<object?> list => list.Count > 0,
        IEnumerable<KeyValuePair<string, object?>> map => map.Any(),
        _ => true,
    };

    private static bool IsText(object? value, string text) => value is string s && string.Equals(s, text, StringComparison.Ordinal);

    private static object? Get(OrderedDictionary<string, object?> map, string key) => map.TryGetValue(key, out var value) ? value : null;

    private static string Name(object? value) => PythonFloat.TypeName(value);

    private static bool IsInt(object? value) => value is long or BigInteger;

    private static BigInteger AsInt(object? value) => value is long l ? l : (BigInteger)value!;

    private static string Show(BigInteger value) => value.ToString(CultureInfo.InvariantCulture);

    // Python's `_choice_label`: the JSON spelling of a bool ("true", "false") and of None ("null"), else `str(v)`.
    private static string Label(object? value) => value switch
    {
        null => "null",
        bool b => b ? "true" : "false",
        string s => s,
        _ => PythonFloat.Repr(value),
    };

    // ── fields ────────────────────────────────────────────────────────────────────

    private static SchemaField EnumField(string path, string name, object? values, object? description)
    {
        // A JSON 'enum' is an array: a bare scalar is refused before it is counted (structured.py:105).
        if (values is not List<object?> list)
            throw new LayaSchemaException($"{path}: 'enum' must be an array of values, got {Name(values)}");
        if (list.Count > LayaStructured.MaxOptions)
            throw new LayaSchemaException($"{path}: {list.Count} options exceeds MAX_OPTIONS={LayaStructured.MaxOptions}");
        if (list.Count == 0)
            throw new LayaSchemaException($"{path}: 'enum' must not be empty");
        // The duplicate labels are refused before a two-valued boolean enum collapses to a noul (`[true, true]`).
        var labels = list.Select(Label).ToList();
        if (labels.Distinct(StringComparer.Ordinal).Count() != labels.Count)
            throw new LayaSchemaException($"{path}: enum values produce duplicate choice labels");
        if (list.All(v => v is bool) && list.Select(v => (bool)v!).Distinct().Count() == 2)
            return NoulField(name, description);
        var question = Question.Choice(Truthy(description) ? description! : $"What is `{name}`?",
                                       labels.Select(label => new KeyValuePair<string, object?>(label, null)));
        var field = new SchemaField(name, QuestionType.Choice, question);
        for (var i = 0; i < list.Count; i++) field.Options.Add((labels[i], list[i]));
        return field;
    }

    private static SchemaField NoulField(string name, object? description) =>
        new(name, QuestionType.Noul, Question.Noul(Truthy(description) ? description! : $"Is `{name}` true?"));

    private static SchemaField ScoreField(string path, string name, OrderedDictionary<string, object?> prop, object? description)
    {
        var lo = Get(prop, "minimum");
        var hi = Get(prop, "maximum");
        // A bool is an int in Python; it is refused as a bound all the same (structured.py:136-145).
        if (lo is bool || hi is bool || !IsInt(lo) || !IsInt(hi))
            throw new LayaSchemaException($"{path}: a numeric field needs integer 'minimum' and 'maximum' to become a score");
        var low = AsInt(lo);
        var high = AsInt(hi);
        if (high < low)
            throw new LayaSchemaException($"{path}: 'maximum' {Show(high)} is below 'minimum' {Show(low)}");
        var span = high - low + 1;
        if (span > LayaStructured.MaxScoreLevels)
            throw new LayaSchemaException(
                $"{path}: {Show(span)} levels exceeds MAX_SCORE_LEVELS={LayaStructured.MaxScoreLevels}; narrow the range or use an enum");
        var levels = Enumerable.Range(0, (int)span).Select(i => (object?)Show(low + i));
        var question = Question.Score(Truthy(description) ? description! : $"Score `{name}` from {Show(low)} to {Show(high)}", levels);
        return new SchemaField(name, QuestionType.Score, question) { Minimum = low, Levels = (int)span };
    }

    // RFC 6901 order: decoding `~0` first would turn `~01` into `/`.
    private static string UnescapePointerToken(string token) =>
        token.Replace("~1", "/", StringComparison.Ordinal).Replace("~0", "~", StringComparison.Ordinal);

    private static (OrderedDictionary<string, object?> Prop, string[] Seen) InlineRef(
        string path, OrderedDictionary<string, object?> prop, OrderedDictionary<string, object?> root, string[] seen)
    {
        var reference = prop["$ref"];
        if (reference is string text && seen.Contains(text, StringComparer.Ordinal))
            throw new LayaSchemaException($"{path}: $ref {PythonFloat.Repr(reference)} is recursive; flatten the schema");
        object? target = null;
        foreach (var (prefix, key) in LocalRefs)
        {
            var defs = Get(root, key);
            if (reference is string r && r.StartsWith(prefix, StringComparison.Ordinal) && defs is OrderedDictionary<string, object?> table)
                target = Get(table, UnescapePointerToken(r[prefix.Length..]));
        }
        if (target is not OrderedDictionary<string, object?> definition)
            throw new LayaSchemaException(
                $"{path}: $ref {PythonFloat.Repr(reference)} does not resolve to an entry of this schema's '$defs' or 'definitions'");
        // a `$ref` the definition carries is an alias, followed by the caller's loop
        var merged = new OrderedDictionary<string, object?>(StringComparer.Ordinal);
        foreach (var (key, value) in definition)
            if (key != "description") merged[key] = value;
        foreach (var (key, value) in prop)
            if (key != "$ref") merged[key] = value;
        return (merged, [.. seen, (string)reference!]);
    }

    private static SchemaField Field(string path, string name, object? property, OrderedDictionary<string, object?> root, string[] seen)
    {
        if (property is not OrderedDictionary<string, object?> prop)
            throw new LayaSchemaException($"{path}: property must be an object, got {Name(property)}");
        while (prop.ContainsKey("$ref")) (prop, seen) = InlineRef(path, prop, root, seen);
        var description = Get(prop, "description");

        // Optional[X] renders as anyOf/oneOf with one non-null branch, and a one-item allOf is that schema itself.
        if (!(prop.ContainsKey("const") || prop.ContainsKey("enum") || prop.ContainsKey("type")))
        {
            if (Get(prop, "allOf") is List<object?> { Count: 1 } wrapped && wrapped[0] is OrderedDictionary<string, object?> first)
            {
                var branch = new OrderedDictionary<string, object?>(first, StringComparer.Ordinal);
                foreach (var (key, value) in prop)
                    if (key != "allOf") branch[key] = value;
                return Field(path, name, branch, root, seen);
            }
            var anyOf = Get(prop, "anyOf");
            var union = Truthy(anyOf) ? anyOf : Get(prop, "oneOf");
            // Only an array of object schemas takes the Optional[...] shortcut; any other union is not a recognised
            // wrapper and reaches the "unsupported schema" rejection below.
            if (union is List<object?> members && members.All(b => b is OrderedDictionary<string, object?>))
            {
                var branches = members
                    .OfType<OrderedDictionary<string, object?>>()
                    .Where(b => !IsText(Get(b, "type"), "null"))
                    .ToList();
                if (branches.Count != 1)
                    throw new LayaSchemaException(
                        $"{path}: only 'Optional[...]' unions (one non-null branch) are supported, got {branches.Count}");
                var branch = new OrderedDictionary<string, object?>(branches[0], StringComparer.Ordinal);
                branch.TryAdd("description", description);
                return Field(path, name, branch, root, seen);
            }
        }
        if (prop.TryGetValue("const", out var constant)) return EnumField(path, name, new List<object?> { constant }, description);
        if (prop.TryGetValue("enum", out var values)) return EnumField(path, name, values, description);

        var jtype = Get(prop, "type");
        if (jtype is List<object?> types)
        {
            // nullable: ["string", "null"]
            var nonNull = types.Where(t => !IsText(t, "null")).ToList();
            if (nonNull.Count > 1)
                throw new LayaSchemaException($"{path}: 'type' has multiple non-null types; unions are not supported");
            jtype = nonNull.Count > 0 ? nonNull[0] : null;
        }
        if (jtype is string kind)
        {
            switch (kind)
            {
                case "boolean":
                    return NoulField(name, description);
                case "string":
                    throw new LayaSchemaException($"{path}: a free string cannot be a fixed option set; use 'enum' or a boolean");
                case "integer" or "number":
                    return ScoreField(path, name, prop, description);
                case "array":
                    throw new LayaSchemaException($"{path}: arrays are not supported; ask one field per element");
                case "object":
                    throw new LayaSchemaException($"{path}: nested objects are not supported; flatten the schema");
            }
        }
        throw new LayaSchemaException($"{path}: unsupported schema {PythonFloat.Repr(prop)}");
    }

    /// <summary>Python's <c>plan_from_json_schema</c>: validate a schema and return one planned field per property.</summary>
    internal static List<SchemaField> Plan(object? schema)
    {
        if (schema is not OrderedDictionary<string, object?> root)
            throw new LayaSchemaException($"expected a JSON schema object, got {Name(schema)}");
        var type = Get(root, "type");
        if (!(type is null || IsText(type, "object")) || !root.ContainsKey("properties"))
            throw new LayaSchemaException("the top level must be an object with 'properties'");
        if (root["properties"] is not OrderedDictionary<string, object?> { Count: > 0 } properties)
            throw new LayaSchemaException("'properties' must be a non-empty object");
        if (properties.Count > LayaStructured.MaxProperties)
            throw new LayaSchemaException($"{properties.Count} properties exceeds MAX_PROPERTIES={LayaStructured.MaxProperties}");
        return [.. properties.Select(p => Field($"properties.{p.Key}", p.Key, p.Value, root, []))];
    }

    /// <summary>Python's <c>_schema_of</c> for a dict: what <c>decide</c> accepts before planning (a pydantic model is not ported).</summary>
    internal static object? SchemaOf(JsonNode? schema)
    {
        var tree = FromNode(schema);
        if (tree is OrderedDictionary<string, object?>) return tree;
        throw new LayaSchemaException($"expected a JSON schema dict or a pydantic model, got {Name(tree)}");
    }

    // ── projection ────────────────────────────────────────────────────────────────

    /// <summary>Python's <c>_project</c>.</summary>
    internal static JsonObject Project(IReadOnlyDictionary<string, Answer> answers, IReadOnlyList<SchemaField> fields)
    {
        var values = new JsonObject();
        foreach (var field in fields)
        {
            if (!answers.TryGetValue(field.Name, out var answer) || answer is null) continue;
            if (answer.LowConfidence)
            {
                values[field.Name] = null;
                continue;
            }
            switch (field.Kind)
            {
                case QuestionType.Noul:
                    // An answer without a `noul` key (another answer type) is no usable answer: the field is omitted.
                    if (answer is not NoulAnswer noul) break;
                    // `_answer_number(answer["noul"])`: a non-finite probability is no usable answer, the field is omitted.
                    // (null, list, string and mapping payloads are n/a: answers are typed doubles.)
                    if (!double.IsFinite(noul.Probability)) break;
                    values[field.Name] = noul.Probability >= 0.5;
                    break;
                case QuestionType.Score:
                    if (ScoreValue(answer, field) is { } level) values[field.Name] = ToNode(level);
                    break;
                default:
                    // An answer without a `choice` key, or naming none of the field's options, is omitted.
                    if (answer is not ChoiceAnswer choice) break;
                    var at = field.Options.FindIndex(o => string.Equals(o.Label, choice.Choice, StringComparison.Ordinal));
                    if (at >= 0) values[field.Name] = ToNode(field.Options[at].Value);
                    break;
            }
        }
        return values;
    }

    // The level the answer reports as the schema's value, or null where it reports none or one outside the field's levels.
    private static object? ScoreValue(Answer answer, SchemaField field)
    {
        // b01d0a13: the candidate levels are the reported keys that are canonical integers (`int(key)` reads them and
        // `key == str(i)`), argmax over `sorted(indices)`. A score answer reports levels 0..n-1; a choice answer's
        // probabilities are keyed by label, so one whose labels are not integers has no candidate and projects nothing.
        var weights = new Dictionary<BigInteger, double>();
        var reported = false;
        switch (answer)
        {
            case ScoreAnswer score:
                reported = score.Probabilities.Count > 0;
                for (var i = 0; i < score.Probabilities.Count; i++) weights[i] = score.Probabilities[i];
                break;
            case ChoiceAnswer choice:
                reported = choice.Probabilities.Count > 0;
                // A dict keeps the last weight of a repeated key.
                foreach (var kv in choice.Probabilities)
                    if (CanonicalInteger(kv.Key) is { } level) weights[level] = kv.Value;
                break;
        }
        BigInteger index;
        if (reported)
        {
            if (weights.Count == 0) return null;
            // `_answer_number(probs...)` per candidate level: one non-finite weight omits the whole field. (A non-dict
            // `probabilities` is n/a: they are typed.) Otherwise `max(sorted(indices), key=...)`: the first greatest wins.
            if (weights.Values.Any(w => !double.IsFinite(w))) return null;
            var order = weights.Keys.Order().ToList();
            var best = order[0];
            foreach (var i in order.Skip(1))
                if (weights[i] > weights[best]) best = i;
            index = best;
        }
        else if (answer is not ScoreAnswer)
        {
            // Neither `probabilities` nor `score`: no usable answer.
            return null;
        }
        else
        {
            // `int(round(float(answer.get("score", 0.0))))`: the expected level, rounded half to even, with no minimum taken off.
            var score = ((ScoreAnswer)answer).Score;
            // `_answer_number(answer["score"])`: a non-finite score is no usable answer, the field is omitted.
            if (!double.IsFinite(score)) return null;
            index = new BigInteger(Math.Round(score, MidpointRounding.ToEven));
        }
        // An index past the field's own levels is no usable answer.
        if (index < 0 || index >= field.Levels) return null;
        var total = (field.Minimum ?? BigInteger.Zero) + index;
        return total >= long.MinValue && total <= long.MaxValue ? (object)(long)total : total;
    }

    // `int(key)` succeeds and `key == str(i)`: an ASCII integer without sign (but for a minus), padding, underscores or
    // leading zeros. Python also refuses to read an integer string of more than 4300 digits.
    private static BigInteger? CanonicalInteger(string key)
    {
        var digits = key.StartsWith('-') ? key.AsSpan(1) : key.AsSpan();
        if (digits.Length == 0 || digits.Length > 4300) return null;
        foreach (var c in digits) if (c is < '0' or > '9') return null;
        if (digits[0] == '0' && (digits.Length > 1 || key.Length > 1)) return null;
        return BigInteger.Parse(key, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
    }
}
