#!/usr/bin/env python3
"""Generate and verify TypeScript parity fixtures from Python `laya.common.ece_score`.

    python laya-ts/scripts/ece_score_fixtures.py
    python laya-ts/scripts/ece_score_fixtures.py --check

Records Python's exact IEEE 754 float64 results and ValueError refusal messages
over a deterministic corpus covering empty inputs, bin edges, boundary values,
array sizes crossing NumPy's pairwise summation thresholds (8 and 128), and
invalid `bins` values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "laya-ts/fixtures/ece-score.json"


def load_ece_score(root: Path):
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from laya.common import ece_score

    return ece_score


def provenance(root: Path) -> dict:
    path = root / "laya/common.py"
    hashes = {"laya/common.py": hashlib.sha256(path.read_bytes()).hexdigest()}

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "modified_reference_files": git("status", "--porcelain", "--", "laya/common.py"),
        "files": hashes,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def _naive_ece(conf: list[float], correct: list[float | bool], bins: int = 15) -> float:
    if len(conf) == 0:
        return float("nan")
    step = 1.0 / bins
    edges = [k * step for k in range(bins)] + [1.0]
    e = 0.0
    n = len(conf)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        sc = []
        sy = []
        for c, y in zip(conf, correct):
            if (c >= lo if i == 0 else c > lo) and c <= hi:
                sc.append(float(c))
                sy.append(1.0 if y is True else (0.0 if y is False else float(y)))
        if sc:
            cs = 0.0
            for v in sc:
                cs += v
            ys = 0.0
            for v in sy:
                ys += v
            e += (len(sc) / n) * abs(cs / len(sc) - ys / len(sc))
    return e


def _encode_result(val: float):
    if math.isnan(val):
        return "NaN"
    return val


def build_cases(ece_score) -> list[dict]:
    rng = np.random.default_rng(1705)
    raw: list[tuple[str, list[float], list[int | float | bool], int | None]] = [
        ("empty-default", [], [], None),
        ("empty-bins-7", [], [], 7),
        ("single-zero", [0.0], [1], 15),
        ("single-one", [1.0], [0], 15),
        ("zero-and-one-int", [0.0, 1.0], [1, 1], 15),
        ("zero-and-one-bool", [0.0, 1.0], [True, False], 15),
        ("perfectly-calibrated-bins-15", [0.9] * 100, [1] * 90 + [0] * 10, 15),
        ("perfectly-calibrated-bins-7", [0.9] * 100, [True] * 90 + [False] * 10, 7),
        ("certain-and-wrong", [1.0] * 10, [0] * 10, 15),
        ("bins-1-boundaries", [0.0, 0.5, 1.0], [False, True, True], 1),
        ("out-of-range-mixed", [-0.25, 0.0, 0.5, 1.0, 1.25], [1, 0, 1, 1, 0], 15),
        ("all-out-of-range", [-0.1, 1.1], [1, 0], 15),
    ]

    # Exact bin edges: both k/bins and np.linspace(0, 1, bins + 1), plus ULP neighbors.
    for b in (15, 7):
        edges = np.linspace(0, 1, b + 1).tolist()
        k_over_b = [k / b for k in range(b + 1)]
        edge_conf = edges + k_over_b
        edge_corr = [i % 2 == 0 for i in range(len(edge_conf))]
        raw.append((f"bin-edges-exact-{b}", edge_conf, edge_corr, b))

        neighbor_conf = []
        for e in edges[1:-1]:
            neighbor_conf.extend([math.nextafter(e, 0.0), e, math.nextafter(e, 1.0)])
        neighbor_corr = [i % 3 == 0 for i in range(len(neighbor_conf))]
        raw.append((f"bin-edges-neighbors-{b}", neighbor_conf, neighbor_corr, b))

    # Random arrays crossing NumPy's pairwise_sum thresholds (<8, 8, 9, 16, 127, 128, 129, 257).
    for size, use_bool in [
        (5, False),
        (8, True),
        (9, False),
        (16, True),
        (127, False),
        (128, True),
        (129, False),
        (257, True),
    ]:
        conf_arr = rng.random(size).tolist()
        corr_raw = rng.integers(0, 2, size=size).tolist()
        corr_arr = [bool(x) for x in corr_raw] if use_bool else corr_raw
        raw.append((f"random-n{size}-bins1", conf_arr, corr_arr, 1))

    # Multi-bin random arrays with bins=15 (default) and bins=7.
    for name, size, b, use_bool in [
        ("random-n300-default", 300, None, False),
        ("random-n500-bins7", 500, 7, True),
    ]:
        conf_arr = rng.random(size).tolist()
        corr_raw = rng.integers(0, 2, size=size).tolist()
        corr_arr = [bool(x) for x in corr_raw] if use_bool else corr_raw
        raw.append((name, conf_arr, corr_arr, b))

    # >128 elements concentrated in one interior bin of bins=15.
    lo, hi = 2.0 / 15.0, 3.0 / 15.0
    conc_conf = (lo + (hi - lo) * rng.random(260)).tolist()
    conc_corr = [bool(x) for x in rng.integers(0, 2, size=260).tolist()]
    raw.append(("random-n260-single-bin-of-15", conc_conf, conc_corr, 15))

    # Non-0/1 float correct values with >128 elements.
    float_conf = rng.random(150).tolist()
    float_corr = rng.random(150).tolist()
    raw.append(("random-n150-float-correct-bins1", float_conf, float_corr, 1))

    cases = []
    pairwise_differs_count = 0
    for name, conf, correct, bins in raw:
        conf_np = np.asarray(conf, dtype=float)
        if correct and isinstance(correct[0], bool):
            corr_np = np.asarray(correct, dtype=bool)
        else:
            corr_np = np.asarray(correct, dtype=float)
        if bins is None:
            got = ece_score(conf_np, corr_np)
            naive = _naive_ece(conf, correct)
        else:
            got = ece_score(conf_np, corr_np, bins=bins)
            naive = _naive_ece(conf, correct, bins=bins)
        if len(conf) > 128 and not math.isnan(got) and got != naive:
            pairwise_differs_count += 1
        entry: dict = {
            "name": name,
            "conf": conf,
            "correct": correct,
            "expected": _encode_result(got),
        }
        if bins is not None:
            entry["bins"] = bins
        cases.append(entry)

    assert pairwise_differs_count >= 1, (
        "corpus must include at least one >128-element case where pairwise sum differs from naive left-fold"
    )
    return cases


def build_refusals(ece_score) -> list[dict]:
    sample_conf = np.array([0.9, 0.1], dtype=float)
    sample_corr = np.array([1, 0], dtype=float)
    empty_conf = np.array([], dtype=float)
    empty_corr = np.array([], dtype=float)

    specs: list[tuple[str, object, str | None, bool]] = [
        ("zero", 0, None, False),
        ("negative-one", -1, None, False),
        ("negative-five", -5, None, False),
        ("bool-true", True, None, False),
        ("bool-false", False, None, False),
        ("float-1.5", 1.5, None, False),
        ("string-15", "15", None, False),
        ("none", None, None, False),
        ("nan", float("nan"), "NaN", False),
        ("pos-inf", float("inf"), "Infinity", False),
        ("neg-inf", float("-inf"), "-Infinity", False),
        ("empty-with-zero", 0, None, True),
    ]

    refusals = []
    for name, value, special, empty in specs:
        c = empty_conf if empty else sample_conf
        y = empty_corr if empty else sample_corr
        try:
            ece_score(c, y, bins=value)
        except ValueError as exc:
            entry: dict = {
                "name": name,
                "empty": empty,
                "error": str(exc),
            }
            if special is not None:
                entry["bins_special"] = special
            else:
                entry["bins"] = value
            refusals.append(entry)
        else:
            raise AssertionError(f"expected ValueError for bins={value!r}")
    return refusals


def generate(root: Path) -> dict:
    ece_score = load_ece_score(root)
    return {
        "schema": "laya-ece-score/1",
        "reference": provenance(root),
        "cases": build_cases(ece_score),
        "refusal_cases": build_refusals(ece_score),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-root", type=Path, default=ROOT)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--check", action="store_true", help="compare behavior with committed fixture without writing")
    args = parser.parse_args()
    result = generate(args.python_root.resolve())
    if args.check:
        expected = json.loads(args.fixture.read_text(encoding="utf-8"))
        actual = {k: v for k, v in result.items() if k != "reference"}
        wanted = {k: v for k, v in expected.items() if k != "reference"}
        if json.loads(json.dumps(actual, allow_nan=False)) != wanted:
            raise SystemExit("ece_score fixtures differ from this Python reference")
        print(
            f"PASS: Python reference matches all {len(result['cases'])} ece_score cases "
            f"and {len(result['refusal_cases'])} refusal cases"
        )
    else:
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        fields = []
        for key, value in result.items():
            if key in ("cases", "refusal_cases"):
                encoded = (
                    "[\n"
                    + ",\n".join(
                        "    " + json.dumps(case, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        for case in value
                    )
                    + "\n  ]"
                )
            else:
                encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).replace("\n", "\n  ")
            fields.append(f"  {json.dumps(key)}: {encoded}")
        args.fixture.write_text("{\n" + ",\n".join(fields) + "\n}\n", encoding="utf-8")
        print(f"Wrote {args.fixture} ({args.fixture.stat().st_size} bytes)")
    print(json.dumps(result["reference"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
