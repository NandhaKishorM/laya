"""Model-free regressions for the parity lane: python laya-dotnet/tools/test_ci_tools.py."""

import contextlib
import io
import json
import os
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import mock_open, patch

from google.protobuf.message import DecodeError

import check_test_skips as guard
import dump_golden as dump
import regen_golden as regen


class SkipGuardTests(unittest.TestCase):
    def run_guard(self, outcomes, have=("english",), minimum=1):
        root = ET.Element(guard.NS + "TestRun")
        for outcome, reason in outcomes:
            result = ET.SubElement(root, guard.NS + "UnitTestResult", outcome=outcome, testName="parity")
            ET.SubElement(ET.SubElement(result, guard.NS + "Output"), guard.NS + "StdOut").text = reason
        argv = ["check_test_skips.py", "run.trx", "--min-passed", str(minimum), "--have", *have]
        with patch("sys.argv", argv), patch.object(guard.ET, "parse", return_value=ET.ElementTree(root)):
            with contextlib.redirect_stdout(io.StringIO()):
                return guard.main()

    def test_passed_run(self):
        self.assertEqual(0, self.run_guard([("Passed", "")]))

    def test_absent_checkpoint_is_allowed(self):
        self.assertEqual(0, self.run_guard([
            ("Passed", ""), ("NotExecuted", "no ONNX artifacts for 'Multilingual'; set LAYA_ONNX_ROOT"),
        ]))

    def test_owned_checkpoint_is_not_allowed(self):
        self.assertEqual(1, self.run_guard([
            ("Passed", ""), ("NotExecuted", "no split ONNX artifact for 'English'; export it"),
        ]))

    def test_missing_goldens_are_not_allowed(self):
        self.assertEqual(1, self.run_guard([
            ("Passed", ""), ("NotExecuted", "no golden data for 'Multilingual'; regenerate"),
        ]))

    def test_unknown_skip_fails_closed(self):
        self.assertEqual(1, self.run_guard([("Passed", ""), ("NotExecuted", "unexpected reason")]))

    def test_failure_and_unknown_outcome_fail(self):
        for outcome in [*guard.FAILING, "Unknown"]:
            with self.subTest(outcome=outcome):
                self.assertEqual(1, self.run_guard([("Passed", ""), (outcome, "")]))

    def test_empty_or_wrong_filter_fails(self):
        self.assertEqual(1, self.run_guard([]))
        self.assertEqual(1, self.run_guard([("Passed", "")], minimum=2))

    def test_router_requires_both_checkpoints(self):
        self.assertTrue(guard.expected_skip(guard.ROUTER, {"english"}))
        self.assertFalse(guard.expected_skip(guard.ROUTER, {"english", "multilingual"}))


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


class StubModeTests(unittest.TestCase):
    """`dump_golden.py --stub` and `regen_golden.py --stub`, with a tiny tokenizer in place of a checkpoint's."""

    def checkpoint(self, directory):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        words = ["[UNK]", "[PAD]", "[MASK]", "[CLS]", "[SEP]", "a", "b", "hello"]
        tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", mask_token="[MASK]",
            cls_token="[CLS]", sep_token="[SEP]").save_pretrained(os.path.join(directory, "tokenizer"))
        with open(os.path.join(directory, "rl_agent_config.json"), "w", encoding="utf-8") as f:
            json.dump({"max_len": 64, "head_max_len": 32, "temperature": [1.0, 1.0, 1.0]}, f)

    def test_agent_answers_with_the_go_stub_and_the_session_is_put_back(self):
        questions = {"q": {"type": "choice", "instructions": "a", "criteria": ["a", "b"]}}
        original = dump.ort.InferenceSession
        with tempfile.TemporaryDirectory() as directory:
            self.checkpoint(directory)
            log = []
            agent = dump.build_stub_agent(directory, log)
            self.assertIs(original, dump.ort.InferenceSession)
            results = agent.predict_batch(["hello a", "hello b a"], questions, batch_size=1)
        self.assertEqual(2, len(results))
        self.assertEqual([[1, 14], [1, 15]], agent.session.runs)
        self.assertEqual(2, len(log))
        for call, rows in zip(log, [1, 1]):
            self.assertEqual(rows, call["rows"])
            self.assertEqual(sorted(call), ["id_sums", "length", "marker_sums", "markers", "qtypes", "rows", "tokens"])
        # the stub's own formula: the first marker column of a one-row run
        s = log[0]["id_sums"][0]
        self.assertAlmostEqual(((s % 97) - 48) / 8, agent.session.session.run(
            None, {"input_ids": dump.np.array([[s]]), "attention_mask": dump.np.array([[1]]),
                   "marker_pos": dump.np.array([[0]]), "marker_mask": dump.np.array([[True]]),
                   "qtype": [0]})[0][0][0])

    def test_port_vectors_are_the_stub_s_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stub_port.json")
            with contextlib.redirect_stdout(io.StringIO()):
                dump.record_stub_port(path)
            with open(path, encoding="utf-8") as f:
                vectors = json.load(f)["vectors"]
        self.assertEqual(len(dump.STUB_PORT_FEEDS), len(vectors))
        for vector in vectors:
            sums = [sum(i for i, m in zip(ids, mask) if m == 1)
                    for ids, mask in zip(vector["input_ids"], vector["attention_mask"])]
            self.assertEqual(sums, vector["call"]["id_sums"])
            for s, logits, acts in zip(sums, vector["logits"], vector["act_logits"]):
                self.assertEqual([((s + 31 * j) % 97 - 48) / 8 for j in range(len(logits))], logits)
                self.assertEqual([((s + 17 * c) % 97 - 48) / 8 for c in range(2)], acts)

    def test_every_case_of_every_family_is_recorded_once_and_the_subset_names_real_cases(self):
        recorded = [case["name"] for cases, _, _, _ in dump.stub_case_groups() for case in cases]
        self.assertEqual(len(recorded), len(set(recorded)))
        every = {case["name"] for cases in (
            dump.CASES, dump.ERROR_CASES, dump.SHORTLIST_E2E_CASES, dump.LONG_CASES, dump.LONG_ERROR_CASES,
            dump.BATCH_CASES, dump.BATCH_ERROR_CASES, dump.MIN_CONFIDENCE_CASES, dump.MIN_CONFIDENCE_ERROR_CASES,
            dump.LANG_CASES, dump.BUDGET_CASES, dump.BUDGET_ERROR_CASES, dump.LANG_BATCH_CASES,
            dump.LANG_BATCH_ERROR_CASES, dump.LANG_LONG_CASES, dump.CALIBRATION_CASES, dump.CALIBRATION_BATCH_CASES,
            dump.CALIBRATION_LONG_CASES, dump.OPTION_ORDER_CASES, dump.OPTION_ORDER_ERROR_CASES,
            dump.OPTION_ORDER_SHORTLIST_CASES, dump.OPTION_ORDER_LONG_CASES, dump.OPTION_ORDER_LONG_ERROR_CASES,
            dump.OPTION_ORDER_BATCH_CASES, dump.OPTION_ORDER_BATCH_ERROR_CASES, dump.NOUL_LABELS_CASES,
            dump.NOUL_LABELS_ERROR_CASES, dump.NOUL_LABELS_LONG_CASES, dump.NOUL_LABELS_LONG_ERROR_CASES,
            dump.NOUL_LABELS_BATCH_CASES, dump.NOUL_LABELS_BATCH_ERROR_CASES) for case in cases}
        self.assertEqual(every, set(recorded))
        self.assertLessEqual(dump.real_weights_cases(), every)
        self.assertLessEqual(dump.parity_subset(), dump.real_weights_cases())
        self.assertTrue(dump.parity_subset())
        # a refusal never reaches the graph, so none is kept for real weights
        refusals = {case["name"] for cases, expects_error, _, _ in dump.stub_case_groups() if expects_error
                    for case in cases}
        self.assertFalse(refusals & dump.real_weights_cases())

    def test_snapshot_fetches_only_the_config_and_the_tokenizer(self):
        import huggingface_hub

        with patch.object(huggingface_hub, "snapshot_download", return_value="root") as fetch:
            with patch.object(regen, "verify_snapshot") as verify:
                regen.snapshot("multilingual", regen.HF_REVISION, stub=True)
        self.assertEqual(["multilingual/rl_agent_config.json", "multilingual/tokenizer/*"],
                         fetch.call_args.kwargs["allow_patterns"])
        self.assertEqual(("rl_agent_config.json", os.path.join("tokenizer", "tokenizer.json")),
                         verify.call_args.kwargs["required"])


if __name__ == "__main__":
    unittest.main()
