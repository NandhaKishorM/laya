"""`verify/checkpoints.py`: what `--fetch` repairs, and which remedy the failure banner offers.

The script promises the manifest catches "a truncated download or an upstream change ...
rather than turning into quietly wrong answers". Two defects stood between a failure and its
fix, both about the advice a user follows after one:

1. `--fetch` skipped any checkpoint whose file existed, so the banner's instruction -- "fetch
   it with `--fetch`" -- could never repair a truncated transfer. It now re-downloads when
   the size disagrees with the manifest, and leaves a right-sized file alone (no network call).
2. The banner offered one remedy for both causes: `--record`. For a truncated file that
   writes the truncation into the manifest as the new truth. It now separates the two: a size
   mismatch is re-fetched, an equal-sized digest change is the one to review and re-record.
3. Only `model.safetensors` was hashed, so the files a checkpoint equally cannot run without
   had no recorded digest and were not even checked for presence: an edited
   `rl_agent_config.json` moves every confidence number and truncation boundary, and a deleted
   one defers the failure to `laya.load`, while both were reported as matching the manifest.
   A right-sized weights file vouched for the whole directory in `--fetch` too. Each runtime
   file now carries its own digest in an entry's `files` map, written by `--record`.

No network and no real weights: the manifest is rewritten into a temp directory and
`huggingface_hub.snapshot_download` is a stub that writes the files the manifest expects.

Run: python tests/test_verify_checkpoints.py
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "verify" / "checkpoints.py"

spec = importlib.util.spec_from_file_location("verify_checkpoints_under_test", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

GOOD = b"the checkpoint bytes, as fetched at the pinned revision"
# The rest of the runtime set, which a checkpoint is equally unable to load without. The config
# is the one that changes answers silently: these four keys set every confidence number and
# every truncation boundary the agent applies.
CONFIG = b'{"temperature": 1.0, "temperature_by_options": {}, "max_len": 512, "head_max_len": 192}'
TOKENIZER = b'{"fixture": "tokenizer"}'


def manifest_for(relpath, name="english", good=GOOD, files=None):
    entry = {
        "name": name, "repo": "convaiinnovations/laya", "subfolder": None,
        "path": relpath, "file": "model.safetensors",
        "bytes": len(good), "sha256": hashlib.sha256(good).hexdigest(),
        "params": 1, "encoder": "fixture", "context": 8,
    }
    if files is not None:
        entry["files"] = files
    return {
        "repo": "convaiinnovations/laya",
        "revision": "0" * 40,
        "note": "fixture",
        "checkpoints": [entry],
    }


def digest_of(payload):
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


class FakeHub:
    """`huggingface_hub` stand-in: remembers the calls and writes the expected bytes.

    It writes the whole runtime set, not just the weights, because that is what the real
    `snapshot_download` does with these `allow_patterns` -- and a stub that wrote only the
    weights would hide the very gap `--fetch` has to close.
    """

    def __init__(self, payload=GOOD):
        self.payload = payload
        self.calls = []

    def snapshot_download(self, repo, revision=None, local_dir=None, allow_patterns=None):
        # `kept` is whether the weights survived into the download: a truncated file has to be
        # removed first, while a good one must not be re-transferred to repair a 90-byte config.
        self.calls.append({"repo": repo, "revision": revision,
                           "kept": os.path.exists(os.path.join(local_dir, "model.safetensors"))})
        os.makedirs(os.path.join(local_dir, "tokenizer"), exist_ok=True)
        for relname, payload in (("model.safetensors", self.payload),
                                 ("rl_agent_config.json", CONFIG),
                                 ("tokenizer/tokenizer.json", TOKENIZER)):
            with open(os.path.join(local_dir, relname), "wb") as handle:
                handle.write(payload)
        return local_dir


class CheckpointsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.models = self.root / "models"
        (self.models / "laya" / "tokenizer").mkdir(parents=True)
        # A fixture checkpoint is the whole runtime set; a directory holding weights alone is
        # not a loadable checkpoint and must not be the baseline the pass-case tests assert on.
        self.config.write_bytes(CONFIG)
        (self.models / "laya" / "tokenizer" / "tokenizer.json").write_bytes(TOKENIZER)

    def write_manifest(self, **kwargs):
        path = self.root / "checkpoints.json"
        path.write_text(json.dumps(manifest_for("laya/model.safetensors", **kwargs)))
        return path

    def run_script(self, manifest_path, *extra):
        argv = ["checkpoints.py", "--models", str(self.models), *extra]
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(check, "MANIFEST", str(manifest_path)), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = check.main()
        return code, buf.getvalue()

    @property
    def weights(self):
        return self.models / "laya" / "model.safetensors"

    @property
    def config(self):
        return self.models / "laya" / "rl_agent_config.json"

    @property
    def recorded_files(self):
        return {"rl_agent_config.json": digest_of(CONFIG),
                "tokenizer/tokenizer.json": digest_of(TOKENIZER)}

    def test_an_intact_checkpoint_passes(self):
        self.weights.write_bytes(GOOD)
        code, out = self.run_script(self.write_manifest())
        self.assertEqual(code, 0, out)
        self.assertIn("match the manifest", out)

    def test_missing_file_names_the_fetch_command(self):
        code, out = self.run_script(self.write_manifest())
        self.assertEqual(code, 1, out)
        self.assertIn("missing", out)
        self.assertIn("--fetch", out)

    def test_truncated_file_is_reported_with_the_refetch_remedy(self):
        self.weights.write_bytes(GOOD[:5])
        code, out = self.run_script(self.write_manifest())
        self.assertEqual(code, 1, out)
        self.assertIn("size mismatch means the file is incomplete", out)
        self.assertIn("--fetch", out)
        # `--record` here would write the truncation into the manifest as the new truth.
        self.assertNotIn("re-record", out)

    def test_equal_sized_digest_change_points_at_record(self):
        self.weights.write_bytes(b"x" * len(GOOD))
        code, out = self.run_script(self.write_manifest())
        self.assertEqual(code, 1, out)
        self.assertIn("review the files and re-record with", out)
        self.assertNotIn("size mismatch means", out)

    def test_fetch_repairs_a_truncated_file(self):
        self.weights.write_bytes(GOOD[:5])            # what a killed download leaves
        hub = FakeHub()
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            code, out = self.run_script(self.write_manifest(), "--fetch", "--quiet")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(hub.calls), 1, "the truncated file must be re-downloaded")
        self.assertEqual(hub.calls[0]["revision"], "0" * 40, "at the manifest's pinned revision")
        self.assertEqual(self.weights.read_bytes(), GOOD)

    def test_fetch_leaves_a_right_sized_file_alone(self):
        self.weights.write_bytes(GOOD)
        hub = FakeHub()
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            code, out = self.run_script(self.write_manifest(), "--fetch", "--quiet")
        self.assertEqual(code, 0, out)
        self.assertEqual(hub.calls, [], "a verifiable file needs no network call")

    # --- a digest per runtime file, not per checkpoint -----------------------------------

    def test_a_tampered_config_fails_once_its_digest_is_recorded(self):
        """The defect in one line: editing the config moved every answer and still verified."""
        self.weights.write_bytes(GOOD)
        self.config.write_bytes(CONFIG.replace(b'"temperature": 1.0', b'"temperature": 9.9'))
        code, out = self.run_script(self.write_manifest(files=self.recorded_files))
        self.assertEqual(code, 1, out)
        self.assertIn("rl_agent_config.json", out)
        self.assertIn(digest_of(CONFIG)["sha256"], out)
        # Equal-sized or not, a content change under a pinned revision is the review-and-record
        # case, never the re-fetch one.
        self.assertIn("review the files and re-record with", out)

    def test_a_missing_config_fails_even_with_nothing_recorded_for_it(self):
        """Presence does not need a digest, so an older manifest still catches an absent file.

        It used to pass here and fail much later, inside `laya.load`.
        """
        self.weights.write_bytes(GOOD)
        self.config.unlink()
        code, out = self.run_script(self.write_manifest())
        self.assertEqual(code, 1, out)
        self.assertIn("missing rl_agent_config.json", out)
        self.assertIn("--fetch", out)
        self.assertNotIn("   OK ", out, "a checkpoint missing a runtime file is not OK")

    def test_unrecorded_digests_are_reported_rather_than_invented(self):
        """An entry predating `files` verifies its weights and says what it cannot check.

        Exit stays 0: there is no recorded value to compare against, and making one up here
        would be worse than naming the gap and the command that closes it.
        """
        self.weights.write_bytes(GOOD)
        code, out = self.run_script(self.write_manifest())
        self.assertEqual(code, 0, out)
        self.assertIn("No recorded digest for the files beside the weights", out)
        self.assertIn("--record", out)

    def test_record_writes_a_digest_for_every_runtime_file(self):
        self.weights.write_bytes(GOOD)
        junk = self.models / "laya" / ".cache" / "huggingface"
        junk.mkdir(parents=True)
        (junk / "download.metadata").write_bytes(b"hub bookkeeping, not the checkpoint")
        path = self.write_manifest()
        code, out = self.run_script(path, "--record")
        self.assertEqual(code, 0, out)
        entry = json.loads(path.read_text())["checkpoints"][0]
        self.assertEqual(entry["files"], self.recorded_files)
        # The weights keep their own `bytes`/`sha256`, so there is one source of truth for them,
        # and hub bookkeeping is not part of the checkpoint's recorded identity.
        self.assertNotIn("model.safetensors", entry["files"])
        self.assertNotIn(".cache/huggingface/download.metadata", entry["files"])
        self.assertEqual(entry["sha256"], hashlib.sha256(GOOD).hexdigest())
        # And what it just recorded is what the verify pass accepts.
        self.assertEqual(self.run_script(path)[0], 0)

    def test_fetch_repairs_a_checkpoint_missing_its_config(self):
        """A right-sized `model.safetensors` used to vouch for the whole directory."""
        self.weights.write_bytes(GOOD)
        self.config.unlink()
        hub = FakeHub()
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            code, out = self.run_script(self.write_manifest(), "--fetch", "--quiet")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(hub.calls), 1, "the missing config must be downloaded")
        self.assertEqual(self.config.read_bytes(), CONFIG)
        self.assertTrue(hub.calls[0]["kept"], "a missing config must not discard good weights")


if __name__ == "__main__":
    unittest.main()
