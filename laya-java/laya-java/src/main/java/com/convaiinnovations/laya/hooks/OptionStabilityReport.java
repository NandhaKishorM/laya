package com.convaiinnovations.laya.hooks;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Per-question option-stability report produced by {@link OptionStabilityHook}.
 *
 * <p>Mirrors the {@code reliability} dict that {@code laya.hooks.OptionStabilityHook} attaches to
 * choice answers in Python. In Java, {@link com.convaiinnovations.laya.Answer} sealed records keep
 * their canonical constructors unchanged, and reports are carried on
 * {@link com.convaiinnovations.laya.Prediction#reliability()}.
 *
 * <p>When no probes ran for a question (e.g. single-option choice, or parallel layout with
 * renaming disabled), {@code probes} is empty and {@code decision}, {@code softStability},
 * {@code stability}, {@code renameStability} and {@code reorderStability} are {@code null}.
 *
 * @param probes           which probe families ran ({@code "reorder"}, {@code "rename"}), or empty
 * @param optionLayout     detected checkpoint option layout ({@code "sequential"} or {@code "parallel"})
 * @param decision         {@code "ACCEPT"}, {@code "VERIFY"}, {@code "ESCALATE"}, or {@code null}
 * @param softStability    unrounded mean probability on the primary choice across variants, or {@code null}
 * @param stability        rounded fraction of non-original variants agreeing with primary choice, or {@code null}
 * @param renameStability  rounded agreement fraction over rename variants, or {@code null}
 * @param reorderStability rounded agreement fraction over reorder variants, or {@code null}
 * @param nVariants        total number of evaluated variants including {@code "original"}
 * @param distinctChoices  sorted distinct non-null mapped choices across variants (Unicode code-point order)
 * @param variantChoices   variant name to mapped choice (insertion order; values may be null)
 * @param variantSupport   variant name to rounded probability on the primary choice (insertion order)
 */
public record OptionStabilityReport(
        List<String> probes,
        String optionLayout,
        String decision,
        Double softStability,
        Double stability,
        Double renameStability,
        Double reorderStability,
        int nVariants,
        List<String> distinctChoices,
        Map<String, String> variantChoices,
        Map<String, Double> variantSupport) {

    public OptionStabilityReport {
        probes = List.copyOf(probes);
        distinctChoices = List.copyOf(distinctChoices);
        variantChoices = Collections.unmodifiableMap(new LinkedHashMap<>(variantChoices));
        variantSupport = Collections.unmodifiableMap(new LinkedHashMap<>(variantSupport));
    }
}
