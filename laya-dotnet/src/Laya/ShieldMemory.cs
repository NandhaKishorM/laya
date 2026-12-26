using System.Collections.Generic;

namespace Laya;

/// <summary>
/// Python's <c>OrderedDict</c> as the shield uses it: constant-time lookup, removal and moving to the end, and
/// the oldest entry dropped once it holds more than <paramref name="limit"/>.
/// </summary>
internal sealed class ShieldBox<T>(int limit)
{
    private readonly Dictionary<string, LinkedListNode<(string Key, T Value)>> _nodes = new(StringComparer.Ordinal);
    private readonly LinkedList<(string Key, T Value)> _order = new();

    internal int Count => _nodes.Count;

    internal IEnumerable<string> Keys => _order.Select(entry => entry.Key);

    /// <summary>Look up without counting it as a use.</summary>
    internal bool TryGet(string key, out T value)
    {
        if (_nodes.TryGetValue(key, out var node))
        {
            value = node.Value.Value;
            return true;
        }
        value = default!;
        return false;
    }

    /// <summary><c>_Box.of</c>: the entry, made if absent, and now the most recently used.</summary>
    internal T Of(string key, Func<T> make)
    {
        if (_nodes.TryGetValue(key, out var node))
        {
            _order.Remove(node);
            _order.AddLast(node);
            return node.Value.Value;
        }
        var value = make();
        Set(key, value);
        return value;
    }

    /// <summary><c>d[key] = value</c>: a new key goes last and may push the first out, a known one keeps its place.</summary>
    internal void Set(string key, T value)
    {
        Put(key, value);
        Trim();
    }

    /// <summary><see cref="Set"/> without the limit, for a load that applies it once every key is in.</summary>
    internal void Put(string key, T value)
    {
        if (_nodes.TryGetValue(key, out var node)) node.Value = (key, value);
        else _nodes[key] = _order.AddLast((key, value));
    }

    /// <summary>Drop the oldest entries over the limit.</summary>
    internal void Trim()
    {
        while (_nodes.Count > Math.Max(limit, 0)) Remove(_order.First!.Value.Key);
    }

    internal void Remove(string key)
    {
        if (_nodes.Remove(key, out var node)) _order.Remove(node);
    }

    internal void Clear()
    {
        _nodes.Clear();
        _order.Clear();
    }
}

/// <summary>An address or a device.</summary>
internal sealed class ShieldSource
{
    internal readonly List<(double Time, string Account)> Fails = [];
    internal readonly List<(double Time, string Account)> Good = [];
    internal readonly List<double> Probes = [];
    internal double BlockedUntil;
    internal double Reported;
}

internal sealed class ShieldAccount
{
    internal double Since;
    internal OrderedDictionary<string, double[]> Devices = new(StringComparer.Ordinal);   // id -> [first, last, confirmed]
    internal OrderedDictionary<string, double[]> Payees = new(StringComparer.Ordinal);    // id -> [first, last paid, largest, confirmed]
    internal readonly List<(double Time, double Amount)> Amounts = [];
    internal readonly List<(double Time, double Amount, string Payee)> Fresh = [];         // payments to new payees
    internal readonly List<double> Fails = [];
    internal OrderedDictionary<string, double> Marks = new(StringComparer.Ordinal);       // contact, password, limit, reported, guessed
    internal OrderedDictionary<string, double> Records = new(StringComparer.Ordinal);     // whose records it opens -> first time
    internal OrderedDictionary<string, double> Reads = new(StringComparer.Ordinal);       // records opened in the last day
    internal OrderedDictionary<string, double> Denied = new(StringComparer.Ordinal);      // record numbers refused lately
    internal double Busiest;
    internal double Day;
    internal double Login;
}

internal sealed class ShieldSession
{
    internal string Account = "";
    internal string Device = "";
    internal string Net = "";
    internal double Start;
    internal double Confirmed;
    internal int Passes;
    internal bool Moved;
    internal readonly List<double> Hops = [];
    internal bool Blocked;
}

internal sealed class ShieldPayee
{
    internal OrderedDictionary<string, (double Time, bool Risky)> Payers = new(StringComparer.Ordinal);
    internal double Reported;
}
