namespace Laya;

/// <summary>
/// CPython's <c>random.Random(seed)</c> for a non-negative integer seed, and the two calls the option-stability hook makes of
/// it: <c>shuffle</c> and, under it, <c>_randbelow</c> by bit-length rejection (<c>Lib/random.py</c>, <c>Modules/_randommodule.c</c>).
/// MT19937 seeded through <c>init_by_array</c> over the seed's 32-bit words, least significant first; a zero seed is one zero word.
/// A different generator would pick different permutations, so every reliability number would differ from Python's.
/// </summary>
internal sealed class PythonRandom
{
    private const int N = 624;
    private const int M = 397;

    private readonly uint[] _mt = new uint[N];
    private int _index;

    /// <summary><c>random.Random(seed)</c>.</summary>
    internal PythonRandom(ulong seed)
    {
        uint[] key = seed <= uint.MaxValue ? [(uint)seed] : [(uint)seed, (uint)(seed >> 32)];
        InitByArray(key);
    }

    private void InitGenrand(uint seed)
    {
        _mt[0] = seed;
        for (var i = 1; i < N; i++)
            _mt[i] = unchecked(1812433253u * (_mt[i - 1] ^ (_mt[i - 1] >> 30)) + (uint)i);
        _index = N;
    }

    private void InitByArray(uint[] key)
    {
        InitGenrand(19650218u);
        var i = 1;
        var j = 0;
        for (var k = Math.Max(N, key.Length); k > 0; k--)
        {
            unchecked
            {
                _mt[i] = (_mt[i] ^ ((_mt[i - 1] ^ (_mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint)j;
            }
            i++;
            j++;
            if (i >= N) { _mt[0] = _mt[N - 1]; i = 1; }
            if (j >= key.Length) j = 0;
        }
        for (var k = N - 1; k > 0; k--)
        {
            unchecked
            {
                _mt[i] = (_mt[i] ^ ((_mt[i - 1] ^ (_mt[i - 1] >> 30)) * 1566083941u)) - (uint)i;
            }
            i++;
            if (i >= N) { _mt[0] = _mt[N - 1]; i = 1; }
        }
        _mt[0] = 0x80000000u;
    }

    /// <summary>The next raw 32-bit output (<c>genrand_uint32</c>).</summary>
    internal uint NextUInt32()
    {
        if (_index >= N)
        {
            int kk;
            uint y;
            for (kk = 0; kk < N - M; kk++)
            {
                y = (_mt[kk] & 0x80000000u) | (_mt[kk + 1] & 0x7fffffffu);
                _mt[kk] = _mt[kk + M] ^ (y >> 1) ^ ((y & 1u) != 0 ? 0x9908b0dfu : 0u);
            }
            for (; kk < N - 1; kk++)
            {
                y = (_mt[kk] & 0x80000000u) | (_mt[kk + 1] & 0x7fffffffu);
                _mt[kk] = _mt[kk + (M - N)] ^ (y >> 1) ^ ((y & 1u) != 0 ? 0x9908b0dfu : 0u);
            }
            y = (_mt[N - 1] & 0x80000000u) | (_mt[0] & 0x7fffffffu);
            _mt[N - 1] = _mt[M - 1] ^ (y >> 1) ^ ((y & 1u) != 0 ? 0x9908b0dfu : 0u);
            _index = 0;
        }
        var r = _mt[_index++];
        r ^= r >> 11;
        r ^= (r << 7) & 0x9d2c5680u;
        r ^= (r << 15) & 0xefc60000u;
        r ^= r >> 18;
        return r;
    }

    /// <summary><c>getrandbits(k)</c> for 0 &lt;= k &lt;= 32: the top <paramref name="k"/> bits of one output.</summary>
    internal uint GetRandBits(int k) => k == 0 ? 0 : NextUInt32() >> (32 - k);

    /// <summary><c>_randbelow(n)</c> for n &gt;= 1: <c>getrandbits(n.bit_length())</c> until it is below n.</summary>
    internal int RandBelow(int n)
    {
        var k = 32 - int.LeadingZeroCount(n);
        var r = GetRandBits(k);
        while (r >= (uint)n) r = GetRandBits(k);
        return (int)r;
    }

    /// <summary><c>shuffle(x)</c>: Fisher-Yates from the end, <c>j = _randbelow(i + 1)</c>.</summary>
    internal void Shuffle<T>(IList<T> x)
    {
        for (var i = x.Count - 1; i >= 1; i--)
        {
            var j = RandBelow(i + 1);
            (x[i], x[j]) = (x[j], x[i]);
        }
    }
}

/// <summary>Python's <c>zlib.crc32</c>: CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320) of the bytes.</summary>
internal static class Crc32
{
    private static readonly uint[] Table = Build();

    private static uint[] Build()
    {
        var table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            var c = n;
            for (var k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[n] = c;
        }
        return table;
    }

    internal static uint Of(ReadOnlySpan<byte> data)
    {
        var crc = 0xFFFFFFFFu;
        foreach (var b in data) crc = Table[(crc ^ b) & 0xFF] ^ (crc >> 8);
        return crc ^ 0xFFFFFFFFu;
    }
}
