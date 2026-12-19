package com.convaiinnovations.laya.decode;

/**
 * CPython 3.12's float {@code sum()} ({@code builtin_sum_impl} in {@code Python/bltinmodule.c}):
 * Neumaier compensated summation, not a plain left-to-right add.
 */
public final class PythonSum {

    private PythonSum() {
    }

    /**
     * Sums {@code values} using CPython 3.12's Neumaier compensated float summation.
     */
    public static double sum(double[] values) {
        double f = 0.0;
        double c = 0.0;
        for (double x : values) {
            double t = f + x;
            c += Math.abs(f) >= Math.abs(x) ? (f - t) + x : (x - t) + f;
            f = t;
        }
        return c != 0.0 && Double.isFinite(c) ? f + c : f;
    }
}
