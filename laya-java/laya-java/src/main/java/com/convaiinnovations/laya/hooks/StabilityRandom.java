package com.convaiinnovations.laya.hooks;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.zip.CRC32;

/**
 * CPython's integer-seeded {@code random.Random(zlib.crc32(seed_key.encode("utf-8")))},
 * restricted to {@code shuffle}.
 *
 * <p>Package-private on purpose: changing the RNG changes which probes run, and this class exists
 * solely to reproduce {@code laya.hooks.make_variants} bit for bit.
 */
final class StabilityRandom {

    private static final int N = 624;
    private static final int M = 397;

    private final int[] state = new int[N];
    private int index = N;

    StabilityRandom(String seedKey) {
        CRC32 crc = new CRC32();
        crc.update(seedKey.getBytes(StandardCharsets.UTF_8));
        int seed = (int) crc.getValue();

        // CPython passes the integer's little-endian 32-bit words to MT19937 init_by_array.
        // A CRC32 fits in one 32-bit word (including 0, which CPython encodes as [0]).
        int[] mt = this.state;
        mt[0] = 19650218;
        for (int i = 1; i < N; i++) {
            mt[i] = (mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1812433253 + i;
        }
        int i = 1;
        for (int k = N; k > 0; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1664525)) + seed;
            if (++i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        for (int k = N - 1; k > 0; k--) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1566083941)) - i;
            if (++i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x80000000;
    }

    private int next() {
        int[] mt = this.state;
        if (this.index >= N) {
            for (int i = 0; i < N; i++) {
                int y = (mt[i] & 0x80000000) | (mt[(i + 1) % N] & 0x7fffffff);
                mt[i] = mt[(i + M) % N] ^ (y >>> 1) ^ ((y & 1) != 0 ? 0x9908b0df : 0);
            }
            this.index = 0;
        }
        int y = mt[this.index++];
        y ^= y >>> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >>> 18;
        return y;
    }

    private int below(int n) {
        int bits = 32 - Integer.numberOfLeadingZeros(n);
        int r;
        // CPython random._randbelow uses n.bit_length(), including when n is a power of two,
        // and consumes another word on rejection.
        do {
            r = next() >>> (32 - bits);
        } while (r >= n);
        return r;
    }

    <T> void shuffle(List<T> values) {
        for (int i = values.size() - 1; i > 0; i--) {
            int j = below(i + 1);
            T tmp = values.get(i);
            values.set(i, values.get(j));
            values.set(j, tmp);
        }
    }
}
