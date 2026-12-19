"""Vega auto-route accuracy and calibration: pure analysis helpers.

``route`` is an output field, ``"auto"`` or ``"review"`` -- there is no ``route=``
input to ``predict``. ``route == "auto"`` is the subset the engine automated;
``route == "review"`` is the subset it escalated, and it does *not* mean the
forced choice was wrong, only that the engine would not stand behind it. This
module keeps those readings apart from each other, and both apart from
calibration:

* **forced-choice accuracy**: ``mean(choice == gold)`` over every answered item;
* **route coverage**: the share with ``route == "auto"``;
* **auto accuracy**: accuracy *within* the auto subset;
* **automated accuracy**: correct-and-auto over *all* items;
* **calibration**: on ``answer_confidence`` (the probability of the reported
  answer), never on ``confidence``, which on Vega is normalised entropy;
* **conformal coverage**: ``gold in prediction_set``, which is neither ECE nor
  a route decision;
* **abstain** and **unbound**: their own rates. ``unbound`` is reported and does
  not route; ``abstain`` is not the same thing as ``route == "review"``.

ECE and Brier are re-exported from :mod:`laya.evals` so a number here stays
comparable with the repository's own published calibration figures:
equal-width bins, ``answer_confidence`` against correctness. Nothing is
re-implemented.

Every helper is pure and takes plain records, so a committed result file can be
re-analysed without loading a model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from laya.evals import brier as _brier, ece as _ece

__all__ = [
    "AnswerRecord", "ReliabilityBin", "RouteMetrics",
    "answer_record", "records_from_result", "route_metrics", "conformal_metrics",
    "reliability", "ece", "brier", "wilson", "exact_mcnemar", "paired_mcnemar",
    "disjoint_split", "zero_shot_vs_fitted", "head_summary",
]

ROUTES = ("auto", "review")


@dataclass(frozen=True)
class AnswerRecord:
    """One answer, flattened to the fields this analysis reads.

    ``choice`` is always a key for a choice question but may be ``None``; a
    missing choice is not a review. ``answer_confidence`` and ``confidence``
    are kept apart on purpose. ``prediction_set`` is ``None`` when the engine
    produced no conformal set.
    """
    question_id: str
    item: int
    gold: str
    choice: Optional[str]
    correct: bool
    answer_confidence: Optional[float]
    confidence: Optional[float]
    probabilities: Mapping[str, float] = field(default_factory=dict)
    prediction_set: Optional[Sequence[str]] = None
    abstain: Optional[bool] = None
    unbound: Optional[bool] = None
    route: Optional[str] = None
    route_reason: Optional[str] = None
    readout: Optional[str] = None
    calibrated: Optional[bool] = None
    input_tokens: int = 0
    truncated: bool = False
    latency_s: float = 0.0
    cell: str = ""


@dataclass(frozen=True)
class ReliabilityBin:
    """One equal-width confidence bin of the reliability table.

    The bounds are the same edges :func:`laya.common.ece_score` uses, so the
    table explains the ECE beside it. ``n`` is the bin's size; the means are
    ``None`` when ``n == 0``, never ``0.0``.
    """
    bin_lower: float
    bin_upper: float
    n: int
    correct: int
    mean_confidence: Optional[float]
    accuracy: Optional[float]
    gap: Optional[float]


@dataclass(frozen=True)
class RouteMetrics:
    """Everything one cell reports, all recomputable from its records.

    A field is ``None`` when it is undefined for that cell (no items, no auto
    subset, no conformal sets), so an empty denominator never reads as 0.0.
    """
    n: int
    forced_choice_accuracy: Optional[float]
    n_auto: int
    n_review: int
    route_coverage: Optional[float]
    auto_accuracy: Optional[float]
    automated_accuracy: Optional[float]
    review_rate: Optional[float]
    abstain_rate: Optional[float]
    unbound_rate: Optional[float]
    n_calibrated: int
    n_truncated: int
    mean_answer_confidence: Optional[float]
    ece: Optional[float]
    brier: Optional[float]
    reliability: List[ReliabilityBin]
    conformal_coverage: Optional[float]
    mean_set_size: Optional[float]
    n_set: int


def _finite(value: Any, where: str) -> Optional[float]:
    """A number or ``None``; refuse a bool, a string and a non-finite value."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("%s is %r: expected a finite number, not a bool" % (where, value))
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("%s is %r: expected a finite number" % (where, value)) from exc
    if not math.isfinite(number):
        raise ValueError("%s is %r: expected a finite number" % (where, value))
    return number


def answer_record(answer: Mapping[str, Any], *, question_id: str, gold: Optional[str] = None,
                  item: int = 0, input_tokens: int = 0,
                  truncated: bool = False, latency_s: float = 0.0,
                  cell: str = "") -> AnswerRecord:
    """One ``out["answers"][qid]`` mapping as a record.

    ``correct`` is ``choice == gold`` and is ``False`` when either is missing:
    a question answered with nothing is not a correct answer. ``route`` is
    validated to be one of ``"auto"``, ``"review"`` or ``None``, because a
    typo there would silently empty the auto subset.
    """
    if not isinstance(answer, Mapping):
        raise ValueError("answer for %r is %r, expected a mapping" % (question_id, answer))
    route = answer.get("route")
    if route is not None and route not in ROUTES:
        raise ValueError("route for %r is %r, expected one of %s or None"
                         % (question_id, route, ", ".join(ROUTES)))
    choice = answer.get("choice")
    probs = answer.get("probabilities") or {}
    if not isinstance(probs, Mapping):
        raise ValueError("probabilities for %r is %r, expected a mapping" % (question_id, probs))
    if int(input_tokens) < 0:
        raise ValueError("input_tokens must be >= 0, got %r" % (input_tokens,))
    pset = answer.get("prediction_set")
    return AnswerRecord(
        question_id=str(question_id),
        item=int(item),
        gold=str(gold) if gold is not None else "",
        choice=None if choice is None else str(choice),
        correct=gold is not None and choice is not None and str(choice) == str(gold),
        answer_confidence=_finite(answer.get("answer_confidence"), "answer_confidence"),
        confidence=_finite(answer.get("confidence"), "confidence"),
        probabilities={str(k): float(v) for k, v in probs.items()},
        prediction_set=None if pset is None else [str(p) for p in pset],
        abstain=answer.get("abstain"),
        unbound=answer.get("unbound"),
        route=route,
        route_reason=answer.get("route_reason"),
        readout=answer.get("readout"),
        calibrated=answer.get("calibrated"),
        input_tokens=int(input_tokens),
        truncated=bool(truncated),
        latency_s=float(latency_s),
        cell=str(cell),
    )


def records_from_result(result: Mapping[str, Any], questions: Mapping[str, Any],
                        gold: Mapping[str, str], *, item: int = 0,
                        latency_s: float = 0.0, cell: str = "") -> List[AnswerRecord]:
    """Every answer in one ``predict``/``predict_long`` result as records.

    ``usage["input_tokens"]`` and ``usage["truncated"]`` are carried onto every
    record of the call, so a truncated cell can never be read as a long-context
    result. A question the result does not answer is a ``KeyError``, not a
    silently shorter list.
    """
    usage = result.get("usage") or {}
    tokens = int(usage.get("input_tokens") or 0)
    truncated = bool(usage.get("truncated"))
    answers = result.get("answers") or {}
    records = []
    for qid in questions:
        if qid not in answers:
            raise KeyError("result has no answer for question %r" % (qid,))
        records.append(answer_record(answers[qid], question_id=qid, gold=gold.get(qid),
                                     item=item, input_tokens=tokens, truncated=truncated,
                                     latency_s=latency_s, cell=cell))
    return records


def _mean(values: Sequence[float]) -> Optional[float]:
    return None if not values else sum(values) / len(values)


def _rate(n: int, d: int) -> Optional[float]:
    return None if d == 0 else n / d


def reliability(confidences: Sequence[float], corrects: Sequence[bool],
                bins: int = 15) -> List[ReliabilityBin]:
    """The equal-width reliability table behind the ECE.

    Bins mirror :func:`laya.common.ece_score` exactly: bin ``i`` is
    ``lo < c <= hi``, except the first, which is ``lo <= c``. A confidence
    outside ``[0, 1]`` is refused rather than clamped into a bin.
    """
    if len(confidences) != len(corrects):
        raise ValueError("confidences and corrects differ in length: %d vs %d"
                         % (len(confidences), len(corrects)))
    if bins < 1:
        raise ValueError("bins must be >= 1, got %r" % (bins,))
    conf = [float(c) for c in confidences]
    for c in conf:
        if not 0.0 <= c <= 1.0:
            raise ValueError("confidence %r is outside [0, 1]" % (c,))
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        members = [(c, bool(y)) for c, y in zip(conf, corrects)
                   if (c >= lo if i == 0 else c > lo) and c <= hi]
        n = len(members)
        correct = sum(1 for _, y in members if y)
        mean_conf = _mean([c for c, _ in members])
        acc = _rate(correct, n)
        out.append(ReliabilityBin(bin_lower=lo, bin_upper=hi, n=n, correct=correct,
                                  mean_confidence=mean_conf, accuracy=acc,
                                  gap=None if mean_conf is None or acc is None else mean_conf - acc))
    return out


def ece(confidences: Sequence[float], corrects: Sequence[bool], bins: int = 15) -> Optional[float]:
    """The repository's own ECE (``laya.evals.ece`` -> ``laya.common.ece_score``)."""
    return _ece(list(confidences), list(corrects), bins=bins)


def brier(confidences: Sequence[float], corrects: Sequence[bool]) -> Optional[float]:
    """The repository's own Brier score (``laya.evals.brier``)."""
    return _brier(list(confidences), list(corrects))


def _pairs(records: Sequence[AnswerRecord]):
    conf = [r.answer_confidence for r in records if r.answer_confidence is not None]
    corr = [r.correct for r in records if r.answer_confidence is not None]
    return conf, corr


def conformal_metrics(records: Sequence[AnswerRecord]) -> Dict[str, Any]:
    """Conformal set coverage and size, separate from ECE and from ``route``.

    Only records that carry a set count; ``n_set`` is the denominator, and a
    record without a set is not silently counted as covered.
    """
    sets = [r for r in records if r.prediction_set is not None]
    n = len(sets)
    sizes = [len(r.prediction_set) for r in sets]
    return {
        "n_set": n,
        "n_missing": len(records) - n,
        "coverage": _rate(sum(1 for r in sets if r.gold in r.prediction_set), n),
        "mean_set_size": _mean([float(s) for s in sizes]),
        "n_singleton": sum(1 for s in sizes if s == 1),
        "n_empty": sum(1 for s in sizes if s == 0),
    }


def route_metrics(records: Sequence[AnswerRecord], bins: int = 15) -> RouteMetrics:
    """The full per-cell summary: forced choice, route, calibration, conformal."""
    n = len(records)
    n_auto = sum(1 for r in records if r.route == "auto")
    n_review = sum(1 for r in records if r.route == "review")
    correct_auto = sum(1 for r in records if r.route == "auto" and r.correct)
    conf, corr = _pairs(records)
    confm = conformal_metrics(records)
    return RouteMetrics(
        n=n,
        forced_choice_accuracy=_rate(sum(1 for r in records if r.correct), n),
        n_auto=n_auto,
        n_review=n_review,
        route_coverage=_rate(n_auto, n),
        auto_accuracy=_rate(correct_auto, n_auto),
        automated_accuracy=_rate(correct_auto, n),
        review_rate=_rate(n_review, n),
        abstain_rate=_rate(sum(1 for r in records if r.abstain is True), n),
        unbound_rate=_rate(sum(1 for r in records if r.unbound is True), n),
        n_calibrated=sum(1 for r in records if r.calibrated is True),
        n_truncated=sum(1 for r in records if r.truncated),
        mean_answer_confidence=_mean(conf),
        ece=ece(conf, corr, bins=bins),
        brier=brier(conf, corr),
        reliability=reliability(conf, corr, bins=bins),
        conformal_coverage=confm["coverage"],
        mean_set_size=confm["mean_set_size"],
        n_set=confm["n_set"],
    )


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    """Wilson score interval for ``k`` of ``n``; ``[0.0, 1.0]`` when ``n == 0``.

    ``[0, 1]`` rather than ``[0, 0]``: an empty denominator supports no claim
    at all, and a zero-width interval would read as certainty.
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError("wilson needs 0 <= k <= n, got k=%r n=%r" % (k, n))
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def exact_mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p for ``b`` discordant pairs one way and ``c`` the other."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be >= 0, got %r and %r" % (b, c))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, p), 6)


def paired_mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    """McNemar between two equally long correctness vectors on the same items.

    ``a_only`` counts items A got right and B wrong; ``b_only`` the reverse.
    Concordant pairs do not enter the test.
    """
    if len(a) != len(b):
        raise ValueError("vectors differ in length: %d vs %d" % (len(a), len(b)))
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    return {"n_paired": len(a), "a_only": a_only, "b_only": b_only,
            "p_exact_mcnemar": exact_mcnemar(a_only, b_only)}


def disjoint_split(items: Sequence[Any], *, test_n: int, cal_n: int,
                   seed: Optional[int] = None) -> Dict[str, List[Any]]:
    """Split ``items`` into disjoint ``train`` / ``calibration`` / ``test`` lists.

    The test and calibration slices are taken from the end, so a caller that
    passes items in a stable order gets a stable split. With ``seed`` the input
    is shuffled first (``random.Random(seed)``), never the system RNG. The
    smallest legal split keeps one training item, so overlapping slices cannot
    be expressed.
    """
    if test_n < 1 or cal_n < 1:
        raise ValueError("test_n and cal_n must be >= 1, got %r and %r" % (test_n, cal_n))
    if len(items) < test_n + cal_n + 1:
        raise ValueError("need at least %d items for %d test + %d calibration + 1 train, got %d"
                         % (test_n + cal_n + 1, test_n, cal_n, len(items)))
    ordered = list(items)
    if seed is not None:
        import random
        random.Random(seed).shuffle(ordered)
    cut = len(ordered) - test_n - cal_n
    return {"train": ordered[:cut], "calibration": ordered[cut:cut + cal_n],
            "test": ordered[cut + cal_n:]}


def head_summary(fit_report: Mapping[str, Any]) -> Dict[str, Any]:
    """``fit_report`` read the way the docs say to read it.

    ``fitted`` says a head was kept; ``used_by_auto`` is the separate fact
    that decides whether ``mode="auto"`` serves it. They are reported apart,
    never conflated. ``ece_before``/``ece_after`` are carried with a note that
    they are measured on the rows that fitted the calibration, not held-out.
    """
    heads = fit_report.get("heads") or {}
    kept = sorted(q for q, r in heads.items() if r.get("fitted"))
    serving = sorted(q for q, r in heads.items() if r.get("used_by_auto"))
    calibration = fit_report.get("calibration") or {}
    return {
        "n_rows": fit_report.get("n_rows"),
        "n_fit": fit_report.get("n_fit"),
        "n_calibrate": fit_report.get("n_calibrate"),
        "kept": kept,
        "serving": serving,
        "fitted_not_serving": sorted(set(kept) - set(serving)),
        "per_question": {q: {k: r.get(k) for k in ("fitted", "used_by_auto", "cv_accuracy",
                                                   "engine_accuracy", "chance", "reason")}
                         for q, r in heads.items()},
        "calibration": {q: {k: v.get(k) for k in ("temperature", "qhat", "ece_before",
                                                 "ece_after", "examples")}
                        for q, v in (calibration.get("questions") or {}).items()},
        "band": calibration.get("band"),
        "band_unreachable": calibration.get("band_unreachable"),
        "ece_note": ("ece_before/ece_after are measured on the rows that fitted the "
                     "calibration, not on held-out data"),
    }


def _summary(m: RouteMetrics) -> Dict[str, Any]:
    return {k: getattr(m, k) for k in (
        "n", "forced_choice_accuracy", "n_auto", "n_review", "route_coverage",
        "auto_accuracy", "automated_accuracy", "review_rate", "abstain_rate",
        "unbound_rate", "mean_answer_confidence", "ece", "brier",
        "conformal_coverage", "mean_set_size", "n_set", "n_truncated")}


def zero_shot_vs_fitted(zero_shot: Sequence[AnswerRecord],
                        fitted: Sequence[AnswerRecord]) -> Dict[str, Any]:
    """The same held-out items before and after ``agent.fit``, paired.

    Both inputs must cover exactly the same ``(question_id, item, cell)`` keys
    -- otherwise a "gain" could just be a different item set. One item is
    answered in several cells, so the cell is part of the identity.
    The paired test is on correctness, and each metric is reported for both
    sides with its delta. ``ece``/``brier`` are on ``answer_confidence``; they
    are not the band's in-sample ``ece_after`` from ``fit_report``.
    """
    key = lambda r: (r.question_id, r.item, r.cell)
    z = {key(r): r for r in zero_shot}
    f = {key(r): r for r in fitted}
    if len(z) != len(zero_shot) or len(f) != len(fitted):
        raise ValueError("duplicate (question_id, item, cell) keys in the input")
    if set(z) != set(f):
        raise ValueError("the two arms are not the same items: %d only zero-shot, %d only fitted"
                         % (len(set(z) - set(f)), len(set(f) - set(z))))
    keys = sorted(z)
    zm, fm = route_metrics(zero_shot), route_metrics(fitted)
    m = paired_mcnemar([z[k].correct for k in keys], [f[k].correct for k in keys])
    n_auto_z = sum(1 for k in keys if z[k].route == "auto")
    n_auto_f = sum(1 for k in keys if f[k].route == "auto")
    delta = lambda a, b: None if a is None or b is None else round(b - a, 4)
    return {
        "n_paired": len(keys),
        "zero_shot": _summary(zm),
        "fitted": _summary(fm),
        "delta_forced_choice_accuracy": delta(zm.forced_choice_accuracy, fm.forced_choice_accuracy),
        "delta_route_coverage": delta(zm.route_coverage, fm.route_coverage),
        "delta_auto_accuracy": delta(zm.auto_accuracy, fm.auto_accuracy),
        "delta_ece": delta(zm.ece, fm.ece),
        "delta_brier": delta(zm.brier, fm.brier),
        "mcnemar": m,
        "wilson_forced_choice": {"zero_shot": wilson(sum(1 for k in keys if z[k].correct), len(keys)),
                                 "fitted": wilson(sum(1 for k in keys if f[k].correct), len(keys))},
        "wilson_route_coverage": {"zero_shot": wilson(n_auto_z, len(keys)),
                                  "fitted": wilson(n_auto_f, len(keys))},
    }
