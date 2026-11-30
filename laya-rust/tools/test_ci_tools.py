"""Model-free regressions: python laya-rust/tools/test_ci_tools.py."""

import contextlib
import inspect
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

from google.protobuf.message import DecodeError

import check_test_skips as guard
import regen_golden as regen
from repr_cases import build_repr_probe


def summary(passed=10, failed=0, ignored=0, filtered=0):
    outcome = "FAILED" if failed else "ok"
    return ("test result: %s. %d passed; %d failed; %d ignored; 0 measured; %d filtered out;\n"
            % (outcome, passed, failed, ignored, filtered))


class SkipGuardTests(unittest.TestCase):
    def check(self, text, minimum=1, allow_filtered=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return guard.check(text, minimum, allow_filtered)

    def test_passed_run_including_empty_sample_and_doc_binaries(self):
        self.assertEqual(0, self.check(summary() + summary(0)))

    def test_early_returns_counted_as_passes_are_rejected(self):
        for reason in [
            "skip: no ONNX artifacts for 'english'",
            "skip: no split-layout ONNX artifacts for 'multilingual'",
            "skip: no golden data for 'typed-decisions'",
            "test parity ... skip: unexpected reason",
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(1, self.check(reason + "\n" + summary()))

    def test_ignored_and_failed_tests_are_rejected(self):
        for text in [summary(ignored=1), summary(failed=1), summary(filtered=1)]:
            with self.subTest(text=text):
                self.assertEqual(1, self.check(text))

    def test_empty_wrong_filter_and_build_errors_fail_closed(self):
        for text in ["", summary(0), summary(1), summary() + "error: compiler failed\n"]:
            with self.subTest(text=text):
                self.assertEqual(1, self.check(text, minimum=2))

    def test_unknown_or_incomplete_runs_fail_closed(self):
        for text in [
            summary() + "test result: Unknown. 1 passed;\n",
            "     Running tests/one.rs (target/one)\n" + summary()
            + "     Running tests/two.rs (target/two)\n",
        ]:
            with self.subTest(text=text):
                self.assertEqual(1, self.check(text))

    def test_shard_floor_is_per_shard_and_selected_checkpoint_skips_fail(self):
        # Each parity shard passes its own --min-passed. A shard that loaded no checkpoint scores
        # only the model-free tests, which a whole-lane floor of 200 would have let through if the
        # other shards had made up the count; its own floor does not.
        model_free_only = summary(passed=60)
        self.assertEqual(0, self.check(model_free_only, minimum=60))
        self.assertEqual(1, self.check(model_free_only, minimum=61))
        self.assertEqual(1, self.check(
            "skip: no ONNX artifacts for 'english'; set LAYA_ONNX_ROOT\n" + summary(passed=500),
            minimum=61))

    def test_name_filtered_shard_is_accepted_only_when_it_says_so(self):
        # A shard selects its tests by name, so every binary reports the rest as filtered out. That
        # is accepted with --allow-filtered, and nothing else about the run is relaxed.
        shard = summary(passed=40, filtered=300) + summary(0, filtered=12)
        self.assertEqual(1, self.check(shard, minimum=40))
        self.assertEqual(0, self.check(shard, minimum=40, allow_filtered=True))
        self.assertEqual(1, self.check(shard, minimum=41, allow_filtered=True))
        self.assertEqual(1, self.check(summary(0, filtered=300), allow_filtered=True))
        for text in [
            "skip: no ONNX artifacts for 'english'\n" + shard,
            summary(passed=40, failed=1, filtered=300),
            summary(passed=40, ignored=1, filtered=300),
            shard + "error: compiler failed\n",
        ]:
            with self.subTest(text=text):
                self.assertEqual(1, self.check(text, minimum=40, allow_filtered=True))

    def test_missing_output_fails(self):
        with patch("sys.argv", ["guard", "missing.log"]), patch.object(
            guard.Path, "read_text", side_effect=FileNotFoundError("missing")
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(1, guard.main())


class ExportCacheTests(unittest.TestCase):
    def validate(self, stamp="expected", sidecar_size=100, length=100, broken_graph=False):
        import onnx

        tensor = onnx.TensorProto(data_location=onnx.TensorProto.EXTERNAL)
        for key, value in [("location", "encoder.onnx.data"), ("length", str(length))]:
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        model = types.SimpleNamespace(graph=types.SimpleNamespace(initializer=[tensor]))

        def size(path):
            if path.endswith(".data"):
                if sidecar_size is None:
                    raise FileNotFoundError(path)
                return sidecar_size
            return 100

        with patch("builtins.open", mock_open(read_data='{"inputs_sha256": "%s"}' % stamp)):
            with patch.object(regen.os.path, "getsize", side_effect=size):
                with patch.object(onnx, "load", return_value=model,
                                  side_effect=DecodeError("broken") if broken_graph else None):
                    return regen.is_valid("artifacts", ["encoder.onnx"], "expected")

    def test_complete_cache_is_reused(self):
        self.assertTrue(self.validate())

    def test_stale_stamp_is_rejected(self):
        self.assertFalse(self.validate(stamp="old"))

    def test_missing_empty_or_truncated_sidecar_is_rejected(self):
        for size in [None, 0, 99]:
            with self.subTest(size=size):
                self.assertFalse(self.validate(sidecar_size=size))

    def test_malformed_graph_is_rejected(self):
        self.assertFalse(self.validate(broken_graph=True))

    def test_cached_exports_still_regenerate_goldens(self):
        with patch.object(regen, "is_valid", return_value=True), patch.object(
            regen, "inputs_hash", return_value="stamp"
        ), patch.object(regen, "run") as run, patch.object(regen, "snapshot") as snapshot:
            regen.regen_checkpoint("english", "artifacts", "revision", False)
        snapshot.assert_not_called()
        run.assert_called_once()
        self.assertIn("dump_golden.py", run.call_args.args[0][1])
        self.assertIn("--checkpoint", run.call_args.args[0])

    def test_routing_regeneration_is_unconditional(self):
        with patch("sys.argv", ["regen", "--checkpoint", "routing"]), patch.object(
            regen, "run"
        ) as run, patch.object(regen.shutil, "rmtree"):
            self.assertEqual(0, regen.main())
        calls = [c.args[0] for c in run.call_args_list]
        self.assertEqual(2, len(calls))
        self.assertIn("dump_routing_golden.py", calls[0][1])
        self.assertIn("--force", calls[0])
        self.assertIn("dump_differential_golden.py", calls[1][1])

    def test_repr_regeneration_needs_no_models(self):
        with patch("sys.argv", ["regen", "--checkpoint", "repr"]), patch.object(
            regen, "run"
        ) as run, patch.object(regen, "regen_checkpoint") as model, patch.object(regen.shutil, "rmtree"):
            self.assertEqual(0, regen.main())
        model.assert_not_called()
        run.assert_called_once()
        self.assertIn("repr_cases.py", run.call_args.args[0][1])


class FloatProbeTests(unittest.TestCase):
    def test_sweep_is_reproducible_and_preserves_bit_patterns(self):
        import math
        import struct

        probe = build_repr_probe()
        self.assertEqual(probe, build_repr_probe())
        self.assertEqual(2261, len(probe))
        self.assertEqual(len(probe), len({entry["bits"] for entry in probe}))
        for entry in probe:
            value = struct.unpack(">d", bytes.fromhex(entry["bits"]))[0]
            self.assertTrue(math.isfinite(value))
            self.assertEqual(repr(value), entry["repr"])
        self.assertEqual(
            "1658206780088562.2",
            next(entry["repr"] for entry in probe if entry["bits"] == "43179085685d83c9"),
        )


class SelfCheckTests(unittest.TestCase):
    def check(self, actual_act, reference_act, actual_logits=None):
        import numpy as np
        import torch
        import dump_golden as dump

        arrays = {f"single_noul/{n}": np.zeros((1, 2), dtype=np.int64)
                  for n in ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]}
        arrays["single_noul/ref_logits"] = np.array([[0.1, 0.2]], dtype=np.float32)
        arrays["single_noul/ref_act"] = np.array([reference_act], dtype=np.float32)

        class Fixture:
            files = list(arrays)

            def __getitem__(self, key):
                return arrays[key]

        logits = arrays["single_noul/ref_logits"] if actual_logits is None else np.array(
            [actual_logits], dtype=np.float32
        )
        agent = types.SimpleNamespace(model=lambda *args: (
            torch.from_numpy(logits), torch.tensor([actual_act], dtype=torch.float32)
        ))
        with patch.object(dump.os.path, "exists", return_value=True), patch.object(
            dump.np, "load", return_value=Fixture()
        ), contextlib.redirect_stdout(io.StringIO()):
            return dump.self_check(agent, "artifacts")

    def test_saturated_act_logits_may_drift_without_changing_signal(self):
        report = self.check([4807.878, -3937.442], [4807.720, -3937.599])
        self.assertGreater(report["single_noul"]["act_maxdiff"], 0.15)
        self.assertEqual(0.0, report["single_noul"]["act_probs_maxdiff"])

    def test_real_probability_drift_is_rejected_even_below_old_logit_tolerance(self):
        with self.assertRaisesRegex(SystemExit, "act_probs.*refusing"):
            self.check([0.005, 0.0], [0.0, 0.0])

    def test_saturated_action_flip_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.check([-3937.599, 4807.720], [4807.720, -3937.599])

    def test_small_unsaturated_probability_drift_is_accepted(self):
        report = self.check([0.0002, 0.0], [0.0, 0.0])
        self.assertLess(report["single_noul"]["act_probs_maxdiff"], 1e-4)

    def test_option_logit_drift_remains_rejected(self):
        with self.assertRaises(SystemExit):
            self.check([0.0, 0.0], [0.0, 0.0], [0.102, 0.2])

    def test_nonfinite_or_wrong_shape_outputs_fail_closed(self):
        for actual, reference in [
            ([float("nan"), 0.0], [0.0, 0.0]),
            ([float("inf"), 0.0], [0.0, 0.0]),
            ([0.0, 0.0], [float("nan"), 0.0]),
            ([0.0], [0.0, 0.0]),
        ]:
            with self.subTest(actual=actual, reference=reference), self.assertRaises(SystemExit):
                self.check(actual, reference)


class FamilyFilterTests(unittest.TestCase):
    """--family: record only some families of the cases."""

    def setUp(self):
        import dump_golden

        self.dump = dump_golden
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_dir = Path(self.tmp.name)

    def record(self, families=None, out=None, name="onnx", subset_only=False):
        """Run dump_golden.run_checkpoint with every model-backed step replaced by a stub. Unless `subset_only`,
        every case is kept (as the stub records them), so the family filter is tested on its own."""
        dump = self.dump
        out = out or self.tmp_dir / "out"
        (self.tmp_dir / name).mkdir(exist_ok=True)
        class Tok(types.SimpleNamespace):
            def __call__(self, *args, **kwargs):
                return {"input_ids": []}

        tok = Tok(pad_token_id=0, cls_token_id=1, sep_token_id=2, mask_token_id=3, unk_token_id=4,
                  mask_token="m", cls_token="c", sep_token="s", pad_token="p")
        agent = types.SimpleNamespace(tok=tok, cfg={}, temperature=[1.0], temperature_by_options={})
        stub = lambda *a, **k: {}  # noqa: E731
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            stack.enter_context(patch.object(dump, "build_agent", return_value=agent))
            stack.enter_context(patch.object(dump, "self_check", return_value={}))
            # Every recorder, so a case family added later (tournament, calibration, ...) is stubbed too.
            recorders = sorted(n for n in vars(dump)
                               if n.startswith("record_") and n != "record_index" and callable(getattr(dump, n)))
            for fn in recorders + ["build_repr_probe"]:
                stack.enter_context(patch.object(dump, fn, side_effect=stub))
            if not subset_only:
                stack.enter_context(patch.object(dump, "real_weights_wanted", return_value=True))
            dump.run_checkpoint(str(self.tmp_dir / name), str(out), families)
        with open(out / "index.json", encoding="utf-8") as f:
            index = json.load(f)
        with open(out / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        return out, index, meta

    def test_selection_parsing(self):
        parse = self.dump.parse_families
        self.assertEqual(self.dump.FAMILIES, parse(None))
        self.assertEqual(self.dump.FAMILIES, parse([]))
        self.assertEqual(("batch",), parse(["batch"]))
        # Canonical order, and a repeated flag is harmless.
        self.assertEqual(("standard", "long"), parse(["long", "standard", "long"]))
        with self.assertRaisesRegex(SystemExit, "unknown --family"):
            parse(["fast"])
        self.assertEqual(self.dump.FAMILIES, tuple(regen.FAMILIES))

    def test_regen_passes_the_selection_through(self):
        self.assertEqual([], regen.family_args(None))
        self.assertEqual(["--family", "batch"], regen.family_args(["batch"]))
        self.assertEqual(["--family", "standard", "--family", "long"],
                         regen.family_args(["long", "standard"]))
        with patch.object(regen, "is_valid", return_value=True), patch.object(
            regen, "inputs_hash", return_value="stamp"
        ), patch.object(regen, "run") as run:
            regen.regen_checkpoint("english", "artifacts", "revision", False)
            self.assertNotIn("--family", run.call_args.args[0])
            regen.regen_checkpoint("english", "artifacts", "revision", False, ["batch"])
            self.assertEqual(["--family", "batch"], run.call_args.args[0][-2:])
        with patch("sys.argv", ["regen", "--checkpoint", "english", "--family", "long"]), patch.object(
            regen, "regen_checkpoint"
        ) as one, patch.object(regen.shutil, "rmtree"):
            self.assertEqual(0, regen.main())
        self.assertEqual(["long"], one.call_args.args[4])

    def test_export_stamp_ignores_the_selection_so_shards_share_one_cache(self):
        self.assertEqual(regen.inputs_hash("revision"), regen.inputs_hash("revision"))
        self.assertNotIn("family", inspect.getsource(regen.inputs_hash))

    def test_default_records_everything_and_adds_nothing_to_meta(self):
        _, index, meta = self.record()
        self.assertNotIn("families", meta)
        self.assertEqual(index, self.record(self.dump.FAMILIES, self.tmp_dir / "all")[1])
        self.assertTrue(any(e.get("kind") == "batch" and not e["expects_error"] for e in index))
        self.assertTrue(any(e.get("kind") == "long" and not e["expects_error"] for e in index))

    def test_families_partition_the_cases(self):
        _, full, _ = self.record()
        parts = {f: self.record([f], self.tmp_dir / f)[1] for f in self.dump.FAMILIES}
        names = [e["name"] for f in self.dump.FAMILIES for e in parts[f]]
        self.assertEqual(sorted(e["name"] for e in full), sorted(names))
        self.assertEqual(len(names), len(set(names)))
        for family in ("batch", "long"):
            self.assertTrue(parts[family])
            for entry in parts[family]:
                self.assertEqual(family, entry["kind"])
                self.assertFalse(entry["expects_error"])
        # Every error case, of any kind, and everything without a kind is `standard`.
        standard = {e["name"] for e in parts["standard"]}
        self.assertTrue({e["name"] for e in full if e["expects_error"]} <= standard)
        self.assertTrue({e["name"] for e in full if "kind" not in e} <= standard)
        self.assertTrue(any(e.get("kind") in ("batch", "long") for e in parts["standard"]))
        # A decide case is `standard`, in either kind.
        self.assertTrue({"decide", "decide_batch"} <= {e.get("kind") for e in parts["standard"]})
        for family in ("batch", "long"):
            self.assertFalse({"decide", "decide_batch"} & {e.get("kind") for e in parts[family]})
        # Entries keep the order of the full recording.
        order = [e["name"] for e in full]
        for entries in parts.values():
            positions = [order.index(e["name"]) for e in entries]
            self.assertEqual(sorted(positions), positions)

    def test_filtered_run_leaves_no_committed_case_file_and_names_its_families(self):
        out = self.tmp_dir / "golden"
        self.record(None, out)
        everything = sorted(p.name for p in out.glob("case_*.json"))
        self.assertTrue(everything)
        (out / "case_stale_extra.json").write_text("{}", encoding="utf-8")
        _, index, meta = self.record(["batch", "long"], out)
        self.assertEqual(["batch", "long"], meta["families"])
        on_disk = sorted(p.name for p in out.glob("case_*.json"))
        self.assertEqual(sorted(e["file"] for e in index), on_disk)
        self.assertNotIn("case_stale_extra.json", on_disk)
        self.assertLess(len(on_disk), len(everything))
        # A later full run restores everything, and a meta.json that names no families.
        _, _, meta = self.record(None, out)
        self.assertNotIn("families", meta)
        self.assertEqual(everything, sorted(p.name for p in out.glob("case_*.json")))



    def test_a_full_recording_removes_case_files_its_index_no_longer_names(self):
        out = self.tmp_dir / "out"
        out.mkdir()
        (out / "case_left_the_subset.json").write_text("{}")
        _, index, _ = self.record(None, out)
        on_disk = sorted(p.name for p in out.glob("case_*.json"))
        self.assertEqual(on_disk, sorted(entry["file"] for entry in index))


class RealWeightsSubsetTests(unittest.TestCase):
    """With real weights only the named subset is recorded, no error case among it (one list, also read by the Rust tests)."""

    def setUp(self):
        self.family = FamilyFilterTests("test_selection_parsing")
        self.family.setUp()
        self.addCleanup(self.family.tmp.cleanup)

    REAL_ONLY = ("decide", "decide_batch", "tournament")

    def names(self, index):
        """The recorded names, without the families that have no stub replay (always recorded with real weights)."""
        return {e["name"] for e in index if e.get("kind") not in self.REAL_ONLY}

    def test_every_family_records_only_the_subset_and_no_error_case(self):
        dump = self.family.dump
        subset = {"standard": {"quickstart", "dict_state", "list_state", "single_option", "many_options"},
                  "batch": {"batch_one_state", "batch_sort_partial_window", "batch_sorted"},
                  "long": {"long_punctuation", "long_list"}}
        for family, names in subset.items():
            self.assertEqual(names, dump.subset_names(family))
            _, index, _ = self.family.record([family], self.family.tmp_dir / family, subset_only=True)
            self.assertEqual(names, self.names(index))
        _, everything, _ = self.family.record(None, self.family.tmp_dir / "all", subset_only=True)
        self.assertEqual(set().union(*subset.values()), self.names(everything))
        self.assertFalse(any(e["expects_error"] for e in everything if e.get("kind") not in self.REAL_ONLY))
        self.assertTrue({"decide", "decide_batch", "tournament"} <= {e.get("kind") for e in everything})
        # Without the subset (the stub) the same recording holds the error cases of every kind.
        _, stub_like, _ = self.family.record(None, self.family.tmp_dir / "stub")
        self.assertTrue({"batch", "long"} <= {e.get("kind") for e in stub_like if e["expects_error"]})
        self.assertTrue(any(e["expects_error"] and "kind" not in e for e in stub_like))

    def test_the_router_cases_are_recorded_for_their_checkpoint_only(self):
        dump = self.family.dump
        subset = set().union(*(dump.subset_names(f) for f in dump.FAMILIES))
        for checkpoint, extra in (("english", {"sample_app_english"}), ("multilingual", {"sample_app_hindi"}),
                                  ("typed-decisions", set())):
            self.assertEqual(extra, dump.router_names(checkpoint))
            _, index, _ = self.family.record(None, self.family.tmp_dir / checkpoint, checkpoint, True)
            self.assertEqual(subset | extra, self.names(index))

    def test_the_subset_file_names_every_family_once(self):
        with open(Path(__file__).resolve().parents[1] / "tests" / "real_weights_subset.json", encoding="utf-8") as f:
            doc = json.load(f)
        cases = doc["cases"]
        names = [c["name"] for c in cases]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual({"standard", "batch", "long"}, {c["family"] for c in cases})
        # The router's cases are plain recordings of their own, not part of the subset.
        dump = FamilyFilterTests("test_selection_parsing")
        dump.setUp()
        self.addCleanup(dump.tmp.cleanup)
        plain = {c["name"] for c in dump.dump.CASES}
        for extra in doc["router"].values():
            self.assertTrue(set(extra) <= plain)
            self.assertFalse(set(extra) & set(names))


class StubTests(unittest.TestCase):
    """--stub: every family on the real agents over Go's stub session, with no graph."""

    def setUp(self):
        import dump_golden

        self.dump = dump_golden
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_dir = Path(self.tmp.name)

    def test_the_stub_is_go_s_formula_over_the_ids_the_mask_keeps(self):
        import numpy as np

        log = []
        feed = {"input_ids": np.array([[5, 6, 7, 99]], dtype=np.int64),
                "attention_mask": np.array([[1, 1, 1, 0]], dtype=np.int64),
                "marker_pos": np.array([[0, 2, 9]], dtype=np.int64),
                "marker_mask": np.array([[True, True, False]]), "qtype": np.array([1], dtype=np.int64)}
        logits, acts = self.dump.stub_session_factory()(log).run(["logits", "act_logits"], feed)
        # s = 5 + 6 + 7 = 18: ((18 + 31j) % 97 - 48) / 8 and ((18 + 17c) % 97 - 48) / 8
        self.assertEqual([[-3.75, 0.125, 4.0]], logits.tolist())
        self.assertEqual([[-3.75, -1.625]], acts.tolist())
        self.assertEqual(np.float32, logits.dtype)
        self.assertEqual([{"rows": 1, "length": 4, "markers": 3, "id_sums": [18], "tokens": [3],
                           "marker_sums": [2], "qtypes": [1]}], log)

    def test_port_vectors_carry_the_feeds_and_what_the_stub_answered(self):
        vectors = self.dump.stub_port_vectors()
        self.assertGreaterEqual(len(vectors), 5)
        for v in vectors:
            self.assertEqual(len(v["input_ids"]), len(v["logits"]))
            self.assertEqual(len(v["input_ids"]), v["call"]["rows"])
            self.assertTrue(all(len(row) == 2 for row in v["act_logits"]))

    def test_the_agent_is_the_real_one_and_the_patch_does_not_outlive_it(self):
        import onnxruntime
        from laya.onnx_agent import ONNXAgent

        checkpoint = self.tmp_dir / "checkpoint"
        (checkpoint / "tokenizer").mkdir(parents=True)
        (checkpoint / "rl_agent_config.json").write_text('{"temperature": [1.0, 2.0, 3.0]}', encoding="utf-8")
        real = onnxruntime.InferenceSession
        log = []
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=types.SimpleNamespace()):
            agent = self.dump.build_stub_agent(str(checkpoint), log)
        self.assertIsInstance(agent, ONNXAgent)
        self.assertIs(real, onnxruntime.InferenceSession)
        self.assertEqual([1.0, 2.0, 3.0], agent.temperature)
        self.assertEqual([], log)

    def test_the_plain_agent_feeds_the_stub_what_the_graph_would_get(self):
        import torch

        log = []
        onnx = types.SimpleNamespace(cfg={}, tok=None, temperature=[1.0], temperature_by_options={},
                                     session=self.dump.stub_session_factory()(log))
        agent = self.dump.build_stub_plain_agent(onnx)
        self.assertIsInstance(agent, self.dump.Agent)
        logits, acts = agent.model(torch.tensor([[5, 6, 7]]), torch.tensor([[1, 1, 1]]), torch.tensor([[0]]),
                                   torch.tensor([[True]]), torch.tensor([0]))
        # One marker is padded to the graph's minimum of two before the session sees it.
        self.assertTrue(agent.model.padded_markers)
        self.assertEqual([[-3.75, 0.125]], logits.tolist())
        self.assertEqual([2], [call["markers"] for call in log])
        self.assertEqual([-3.75, -1.625], acts.tolist()[0])
        self.assertEqual(18, int(agent.model.last["feeds"]["input_ids"].sum()))

    def test_every_case_is_recorded_ok_and_error_with_the_call_log(self):
        dump = self.dump
        seen = []

        def plain(name):
            def record(agent, case, *args):
                seen.append((name, case["name"], args))
                return {"name": case["name"]}

            return record

        def batch(onnx, session, case, expects_error=False, log=None):
            seen.append(("batch", case["name"], (expects_error,)))
            return {"name": case["name"], "stub_calls": []}

        tok = types.SimpleNamespace(pad_token_id=0, cls_token_id=1, sep_token_id=2, mask_token_id=3,
                                    unk_token_id=4, mask_token="m")
        onnx = types.SimpleNamespace(cfg={}, tok=tok, temperature=[1.0], temperature_by_options={},
                                     session=types.SimpleNamespace(run=lambda *a: None))
        out = self.tmp_dir / "stub"
        out.mkdir()
        (out / "case_stale.json").write_text("{}", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(dump, "build_stub_agent", return_value=onnx))
            stack.enter_context(patch.object(dump, "build_stub_plain_agent", return_value="agent"))
            for fn, name in (("record_case", "plain"), ("record_error_case", "error"),
                             ("record_shortlist_case", "shortlist"), ("record_long_case", "long")):
                stack.enter_context(patch.object(dump, fn, side_effect=plain(name)))
            stack.enter_context(patch.object(dump, "record_batch_on", side_effect=batch))
            dump.run_stub_checkpoint(str(self.tmp_dir), str(out))
        self.assertFalse((out / "case_stale.json").exists())
        index = json.loads((out / "index.json").read_text(encoding="utf-8"))
        # Nothing is left out: not an error case, not a case of any family.
        every = (dump.CASES + dump.ERROR_CASES + dump.SHORTLIST_E2E_CASES + dump.LONG_CASES + dump.LONG_ERROR_CASES
                 + dump.BATCH_CASES + dump.BATCH_ERROR_CASES + dump.MIN_CONFIDENCE_CASES
                 + dump.MIN_CONFIDENCE_ERROR_CASES + dump.LANG_CASES + dump.BUDGET_CASES + dump.BUDGET_ERROR_CASES
                 + dump.LANG_BATCH_CASES + dump.LANG_BATCH_ERROR_CASES + dump.LANG_LONG_CASES
                 + dump.CALIBRATION_CASES + dump.CALIBRATION_BATCH_CASES + dump.CALIBRATION_LONG_CASES
                 + dump.OPTION_ORDER_CASES + dump.OPTION_ORDER_ERROR_CASES + dump.OPTION_ORDER_SHORTLIST_CASES
                 + dump.OPTION_ORDER_LONG_CASES + dump.OPTION_ORDER_LONG_ERROR_CASES
                 + dump.OPTION_ORDER_BATCH_CASES + dump.OPTION_ORDER_BATCH_ERROR_CASES
                 + dump.NOUL_LABELS_CASES + dump.NOUL_LABELS_ERROR_CASES + dump.NOUL_LABELS_LONG_CASES
                 + dump.NOUL_LABELS_LONG_ERROR_CASES + dump.NOUL_LABELS_BATCH_CASES
                 + dump.NOUL_LABELS_BATCH_ERROR_CASES)
        self.assertEqual(sorted(c["name"] for c in every), sorted(e["name"] for e in index))
        self.assertEqual(len(every), len(seen))
        errors = (dump.ERROR_CASES + dump.BATCH_ERROR_CASES + dump.LONG_ERROR_CASES + dump.LANG_BATCH_ERROR_CASES
                  + dump.MIN_CONFIDENCE_ERROR_CASES + dump.BUDGET_ERROR_CASES + dump.OPTION_ORDER_ERROR_CASES
                  + dump.OPTION_ORDER_LONG_ERROR_CASES + dump.OPTION_ORDER_BATCH_ERROR_CASES
                  + dump.NOUL_LABELS_ERROR_CASES + dump.NOUL_LABELS_LONG_ERROR_CASES
                  + dump.NOUL_LABELS_BATCH_ERROR_CASES)
        self.assertEqual(len(errors), sum(e["expects_error"] for e in index))
        self.assertEqual({None, "long", "batch", "shortlist"}, {e.get("kind") for e in index})
        kinds = {case: name for name, case, _ in seen}
        self.assertEqual("shortlist", kinds["shortlist_many_options"])
        recorded = {c["name"]: json.loads((out / c["file"]).read_text(encoding="utf-8")) for c in index}
        # Every recording carries the calls its case made.
        self.assertTrue(all("stub_calls" in rec for rec in recorded.values()))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(3, meta["special_tokens"]["mask_id"])

    def test_a_case_records_only_the_calls_it_made(self):
        log = [{"rows": 99}]

        def record(agent, case):
            log.append({"rows": 1})
            return {"name": case["name"]}

        with patch.object(self.dump, "record_case", side_effect=record):
            recorders = self.dump.stub_recorders("agent", "onnx", "session", log)
            rec = recorders.plain({"name": "x"})
        # The log is cleared before the case runs, so only this case's calls are kept.
        self.assertEqual([{"rows": 1}], rec["stub_calls"])
        with patch.object(self.dump, "record_error_case", return_value={"name": "y"}):
            self.assertEqual([], self.dump.stub_recorders("agent", "onnx", "session", log).error({"name": "y"})["stub_calls"])

    def test_a_batch_error_case_records_the_calls_it_made(self):
        log = [{"rows": 99}]

        def predict_batch(*args, **kwargs):
            log.append({"rows": 1})
            raise ValueError("no")

        onnx = types.SimpleNamespace(cfg={}, predict_batch=predict_batch)
        session = types.SimpleNamespace(runs=[])
        case = {"name": "x", "states": ["s"], "questions": {}, "error_type": "ValueError"}
        with patch.object(self.dump, "with_lang_temperatures"):
            rec = self.dump.record_batch_on(onnx, session, case, True, log)
        self.assertEqual("ValueError", rec["error_type"])
        # The log is cleared before the case runs, so only this case's calls are kept.
        self.assertEqual([{"rows": 1}], rec["stub_calls"])

    def test_regen_stages_config_and_tokenizer_and_runs_the_stub_dump(self):
        model_dir = self.tmp_dir / "snapshot"
        (model_dir / "tokenizer").mkdir(parents=True)
        (model_dir / "rl_agent_config.json").write_text("{}", encoding="utf-8")
        (model_dir / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
        with patch.object(regen, "snapshot", return_value=str(model_dir)) as snapshot, patch.object(
            regen, "run"
        ) as run:
            regen.regen_stub_checkpoint("english", str(self.tmp_dir / "root"), "revision")
        # Only the config and the tokenizer are fetched: no weights, no export.
        self.assertEqual(regen.STUB_FILES, snapshot.call_args.args[2])
        self.assertNotIn("model.safetensors", regen.STUB_FILES)
        staged = self.tmp_dir / "root" / "onnx-stub" / "english"
        self.assertTrue((staged / "rl_agent_config.json").is_file())
        self.assertTrue((staged / "tokenizer" / "tokenizer.json").is_file())
        cmd = run.call_args.args[0]
        self.assertIn("dump_golden.py", cmd[1])
        self.assertEqual(["--checkpoint", "english", "--stub", "--onnx", str(staged)], cmd[2:])

    def test_regen_stub_selects_checkpoints_and_refuses_what_it_cannot_do(self):
        with patch("sys.argv", ["regen", "--stub", "--checkpoint", "multilingual"]), patch.object(
            regen, "regen_stub_checkpoint"
        ) as one, patch.object(regen, "regen_checkpoint") as real:
            self.assertEqual(0, regen.main())
        self.assertEqual(["multilingual"], [c.args[0] for c in one.call_args_list])
        real.assert_not_called()
        with patch("sys.argv", ["regen", "--stub"]), patch.object(regen, "regen_stub_checkpoint") as one:
            self.assertEqual(0, regen.main())
        self.assertEqual(regen.CHECKPOINTS, [c.args[0] for c in one.call_args_list])
        for extra in (["--family", "batch"], ["--force-export"], ["--checkpoint", "routing"]):
            with self.subTest(extra=extra), patch("sys.argv", ["regen", "--stub"] + extra), patch.object(
                regen, "regen_stub_checkpoint"
            ) as one, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                regen.main()
            one.assert_not_called()


if __name__ == "__main__":
    unittest.main()
