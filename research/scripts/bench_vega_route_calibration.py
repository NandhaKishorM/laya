"""Vega auto-route accuracy and calibration at long context.

#1538 measured **forced-choice** accuracy for the default Vega engine and said,
in its own README finding, that the number is forced-choice and not
auto-route: Vega abstained and routed to review on 17-20 of 20 items in every
cell. This script measures what that left out, on the same construction:

* **route coverage and accuracy within ``route == "auto"``** -- ``route`` is an
  output, ``"auto"`` or ``"review"``; a reviewed item is not a wrong answer;
* **calibration of ``answer_confidence``** (the probability of the reported
  answer) with the repository's own ECE and Brier from :mod:`laya.evals`, a
  reliability table with per-bin ``n``, and conformal ``prediction_set``
  coverage and set size;
* **abstain and unbound rates** as their own quantities -- ``unbound`` is
  reported and does not route;
* an optional **zero-shot vs ``agent.fit``** arm on disjoint train /
  calibration / test *items*, with the paired McNemar test, Wilson intervals,
  and ``fit_report``'s heads read as ``used_by_auto``, not ``fitted``.

    python research/scripts/bench_vega_route_calibration.py --device cuda \\
        --out research/results/vega_route_calibration.json

No model is needed to re-derive the table:

    python research/scripts/bench_vega_route_calibration.py --analyse \\
        research/results/vega_route_calibration.json

n is 20 requests per cell: the intervals are wide, and a null is underpowered,
not equivalence. Every record keeps ``input_tokens`` and ``truncated``, so a
cell that truncated cannot be read as a long-context result.
"""
import argparse, dataclasses, json, os, platform, statistics, sys, time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import transformers
from transformers import AutoTokenizer
import laya

try:
    import vegaml
except ImportError:
    vegaml = None

from research.eval import vega_route_calibration as v
from research.scripts.bench_vega_position import REQUESTS, FILLER, QUESTIONS, place


def cell_key(arm, pad, frac):
    return "%s|%d|%.2f" % (arm, pad, frac)


def build_agent(args, arm):
    if arm == "vega":
        kw = {"vegaml": args.vega_model or True, "device": args.device}
        if args.revision:
            kw["revision"] = args.revision
        if args.vega_max_len:
            kw["max_len"] = args.vega_max_len
        return laya.Agent(**kw)
    kw = {"subfolder": args.classic_subfolder, "device": args.device}
    if args.revision:
        kw["revision"] = args.revision
    return laya.load(args.classic_model, **kw)


def one_call(agent, arm, state, args):
    if arm == "vega":
        return agent.predict_long(state, QUESTIONS)
    return agent.predict(state, QUESTIONS, max_len=args.classic_limit)


def run_cell(agent, arm, pad, frac, requests, reps, args):
    """Every request at one (length, position) cell, as records."""
    records = []
    cell = "%d|%.2f" % (pad, frac)
    for i, (req, gold) in enumerate(requests):
        state = place(reps, frac, req)
        t0 = time.perf_counter()
        result = one_call(agent, arm, state, args)
        latency = time.perf_counter() - t0
        records.extend(v.records_from_result(result, QUESTIONS, {"department": gold},
                                             item=i, latency_s=latency, cell=cell))
    return records


def rows_for(ids, requests, lengths, positions, per_rep):
    """Labelled fit rows for the given request indices, one per (item, cell)."""
    rows = []
    for i in ids:
        req, gold = requests[i]
        for pad in lengths:
            reps = round(pad / per_rep)
            for frac in positions:
                rows.append({"state": place(reps, frac, req),
                             "gold": {"department": gold}})
    return rows


def run_fit(agent, args, requests, lengths, positions, per_rep, zero_shot_records):
    """Fit on train items, calibrate on held-out items, evaluate on unseen items.

    The three item sets are disjoint, so no document the agent is scored on was
    seen by the heads or by the calibration. The zero-shot rows are the ones
    recorded before ``fit`` ran: ``fit`` mutates the agent in place.
    """
    split = v.disjoint_split(list(range(len(requests))), test_n=args.test_items,
                             cal_n=args.cal_items, seed=args.split_seed)
    train_rows = rows_for(split["train"], requests, lengths, positions, per_rep)
    cal_rows = rows_for(split["calibration"], requests, lengths, positions, per_rep)
    report = agent.fit(train_rows, QUESTIONS, calibration_rows=cal_rows,
                       target_precision=args.target_precision)
    fitted = []
    for i in split["test"]:
        req, gold = requests[i]
        for pad in lengths:
            reps = round(pad / per_rep)
            for frac in positions:
                state = place(reps, frac, req)
                t0 = time.perf_counter()
                result = agent.predict_long(state, QUESTIONS)
                fitted.extend(v.records_from_result(result, QUESTIONS, {"department": gold},
                                                    item=i, latency_s=time.perf_counter() - t0,
                                                    cell="%d|%.2f" % (pad, frac)))
    test_items = set(split["test"])
    zero = [r for r in zero_shot_records if r.item in test_items]
    return {
        "split": {k: sorted(v_) for k, v_ in split.items()},
        "n_train_rows": len(train_rows),
        "n_calibration_rows": len(cal_rows),
        "n_test_rows": len(fitted),
        "heads": v.head_summary(report),
        "comparison": v.zero_shot_vs_fitted(zero, fitted),
        "test_zero_shot_records": [dataclasses.asdict(r) for r in zero],
        "test_fitted_records": [dataclasses.asdict(r) for r in fitted],
    }


def run(args):
    lengths = [int(x) for x in args.lengths.split(",")]
    positions = [float(x) for x in args.positions.split(",")]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    requests = REQUESTS[:args.n]

    tok = AutoTokenizer.from_pretrained(args.tokenizer, subfolder=args.subfolder)
    per_rep = len(tok(FILLER, add_special_tokens=False)["input_ids"])
    labels = [g for _, g in REQUESTS]
    meta = {
        "device": args.device,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "laya": getattr(laya, "__version__", None),
        "vegaml": getattr(vegaml, "__version__", None) if vegaml else None,
        "tokenizer": args.tokenizer + "/" + args.subfolder,
        "filler_tokens_per_rep": per_rep,
        "lengths": lengths,
        "positions": positions,
        "arms": arms,
        "n_requests": len(requests),
        "majority_class": round(max(labels.count(l) for l in set(labels)) / len(labels), 4),
        "label_counts": {l: labels.count(l) for l in sorted(set(labels))},
        "bins": args.bins,
        "run_note": args.run_note,
        "note": ("Route is an output: 'auto' or 'review'. Forced-choice accuracy counts every "
                 "answered item; auto accuracy only the auto subset; automated accuracy is "
                 "correct-and-auto over all items. Calibration is on answer_confidence, never on "
                 "confidence, and ECE/Brier are laya.evals' own. n=20 per cell: a null is "
                 "underpowered, not equivalence."),
    }
    cells, records = {}, []
    fit = None
    for arm in arms:
        agent = build_agent(args, arm)
        meta.setdefault("context_tokens", {})[arm] = getattr(agent, "context_tokens", None)
        meta.setdefault("model_id", {})[arm] = getattr(agent, "model_id", None)
        warm = place(round(lengths[0] / per_rep), positions[0], requests[0][0])
        one_call(agent, arm, warm, args)                       # warm-up, not counted
        for pad in lengths:
            reps = round(pad / per_rep)
            for frac in positions:
                cell_records = run_cell(agent, arm, pad, frac, requests, reps, args)
                records.extend(cell_records)
                m = v.route_metrics(cell_records, bins=args.bins)
                cells[cell_key(arm, pad, frac)] = dataclasses.asdict(m)
                print("arm=%-6s pad=%-6d pos=%-4.2f n=%d  fc=%.3f  auto=%d/%d acc=%.3f  ece=%s  "
                      "brier=%s  cov=%s  set=%s  abst=%.2f  unb=%.2f  trunc=%d  tok=%d  med=%.2fs"
                      % (arm, pad, frac, m.n, m.forced_choice_accuracy,
                         m.n_auto, m.n, m.auto_accuracy or 0.0,
                         "%.3f" % m.ece if m.ece is not None else "-",
                         "%.3f" % m.brier if m.brier is not None else "-",
                         "%.3f" % m.conformal_coverage if m.conformal_coverage is not None else "-",
                         "%.2f" % m.mean_set_size if m.mean_set_size is not None else "-",
                         m.abstain_rate or 0.0, m.unbound_rate or 0.0, m.n_truncated,
                         int(statistics.median([r.input_tokens for r in cell_records])),
                         statistics.median([r.latency_s for r in cell_records])), flush=True)
        if args.fit and arm == "vega":
            arm_records = [r for r in records if r.question_id == "department"]
            fit = run_fit(agent, args, requests, lengths, positions, per_rep, arm_records)
            print("\nfit: train=%d cal=%d test rows=%d  serving=%s kept=%s"
                  % (fit["n_train_rows"], fit["n_calibration_rows"], fit["n_test_rows"],
                     fit["heads"]["serving"], fit["heads"]["kept"]), flush=True)
            c = fit["comparison"]
            print("     test n=%d  fc zero=%.3f -> fitted=%.3f (delta=%s)  coverage %s -> %s"
                  "  mcnemar %d/%d p=%s"
                  % (c["n_paired"], c["zero_shot"]["forced_choice_accuracy"],
                     c["fitted"]["forced_choice_accuracy"], c["delta_forced_choice_accuracy"],
                     c["zero_shot"]["route_coverage"], c["fitted"]["route_coverage"],
                     c["mcnemar"]["b_only"], c["mcnemar"]["a_only"],
                     c["mcnemar"]["p_exact_mcnemar"]), flush=True)
        if torch.cuda.is_available():
            meta.setdefault("peak_vram_mb", {})[arm] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            torch.cuda.reset_peak_memory_stats()
        del agent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = {"meta": meta, "cells": cells, "records": [dataclasses.asdict(r) for r in records],
           "fit": fit}
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("\nwrote %s" % dest)
    analyse(args.out)


def analyse(path):
    """Print a committed result. No model, no GPU, no network."""
    data = json.loads(Path(path).read_text())
    meta = data.get("meta") or {}
    print("laya %s  vegaml %s  torch %s  transformers %s  device %s  n=%s  bins=%s"
          % (meta.get("laya"), meta.get("vegaml"), meta.get("torch"), meta.get("transformers"),
             meta.get("device"), meta.get("n_requests"), meta.get("bins")))
    if meta.get("run_note"):
        print("run_note: %s" % meta["run_note"])
    print("\n%-22s %3s %6s %6s %8s %8s %8s %8s %6s %5s %5s %6s %6s"
          % ("cell", "n", "fc", "auto%", "auto_acc", "automated", "ece", "brier", "conf_cov",
             "set", "abst", "unbnd", "trunc"))
    for key, m in data.get("cells", {}).items():
        def f(x, fmt="%.3f"):
            return "-" if x is None else fmt % x
        print("%-22s %3d %6s %6s %8s %8s %8s %8s %6s %5s %5s %6s %6d"
              % (key, m["n"], f(m["forced_choice_accuracy"]), f(m["route_coverage"]),
                 f(m["auto_accuracy"]), f(m["automated_accuracy"]), f(m["ece"]), f(m["brier"]),
                 f(m["conformal_coverage"]), f(m["mean_set_size"], "%.2f"),
                 f(m["abstain_rate"], "%.2f"), f(m["unbound_rate"], "%.2f"), m["n_truncated"]))
    fit = data.get("fit")
    if not fit:
        return
    print("\nfit: split %s" % {k: len(v_) for k, v_ in fit["split"].items()})
    h = fit["heads"]
    print("     n_rows=%s n_fit=%s n_calibrate=%s  serving=%s  kept=%s  fitted_not_serving=%s"
          % (h["n_rows"], h["n_fit"], h["n_calibrate"], h["serving"], h["kept"],
             h["fitted_not_serving"]))
    print("     band=%s  unreachable=%s" % (h["band"], h["band_unreachable"]))
    for q, r in (h["calibration"] or {}).items():
        print("     %s temperature=%s qhat=%s ece_before=%s ece_after=%s  (%s)"
              % (q, r.get("temperature"), r.get("qhat"), r.get("ece_before"),
                 r.get("ece_after"), h["ece_note"]))
    c = fit["comparison"]
    print("     held-out test: n=%d  fc zero=%.3f fitted=%.3f delta=%s  coverage %s -> %s"
          % (c["n_paired"], c["zero_shot"]["forced_choice_accuracy"],
             c["fitted"]["forced_choice_accuracy"], c["delta_forced_choice_accuracy"],
             c["zero_shot"]["route_coverage"], c["fitted"]["route_coverage"]))
    print("     ece %s -> %s (delta %s)  brier %s -> %s  mcnemar %d/%d p=%s  wilson zero=%s fitted=%s"
          % (c["zero_shot"]["ece"], c["fitted"]["ece"], c["delta_ece"],
             c["zero_shot"]["brier"], c["fitted"]["brier"],
             c["mcnemar"]["b_only"], c["mcnemar"]["a_only"], c["mcnemar"]["p_exact_mcnemar"],
             c["wilson_forced_choice"]["zero_shot"], c["wilson_forced_choice"]["fitted"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lengths", default="7000,32000,48000")
    ap.add_argument("--positions", default="0.0,0.5,1.0")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--arms", default="vega", help="comma-separated: vega,classic")
    ap.add_argument("--out", default="research/results/vega_route_calibration.json")
    ap.add_argument("--analyse", metavar="JSON")
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--tokenizer", default="convaiinnovations/laya")
    ap.add_argument("--subfolder", default="multilingual/tokenizer")
    ap.add_argument("--classic-model", default="convaiinnovations/laya")
    ap.add_argument("--classic-subfolder", default="multilingual")
    ap.add_argument("--classic-limit", type=int, default=8192)
    ap.add_argument("--vega-model", default=None)
    ap.add_argument("--vega-max-len", type=int, default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--no-fit", dest="fit", action="store_false", help="skip the zero-shot vs fit arm")
    ap.add_argument("--test-items", type=int, default=5)
    ap.add_argument("--cal-items", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--run-note", default="")
    a = ap.parse_args()
    if a.analyse:
        analyse(a.analyse)
        return
    run(a)


if __name__ == "__main__":
    main()
