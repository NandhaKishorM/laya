package com.convaiinnovations.laya.shield;

import java.util.List;

/**
 * What the shield says about one event (Python {@code laya.shield.Answer}).
 *
 * @param checkId hand it to {@link Shield#confirm} or {@link Shield#report}
 * @param verdict {@code allow_now}, {@code require_approval} or {@code block}
 * @param allow whether the verdict is {@code allow_now}
 * @param reasons why, in Python's order; do not show them to the caller
 * @param score the points
 * @param useOldContact the phone number or email is new: ask on the one from before, or call
 */
public record Answer(String checkId, String verdict, boolean allow, List<String> reasons, double score,
                     boolean useOldContact) {

    /** Keeps the reasons unmodifiable. */
    public Answer {
        reasons = List.copyOf(reasons);
    }
}
