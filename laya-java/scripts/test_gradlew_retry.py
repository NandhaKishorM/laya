#!/usr/bin/env python3
"""Unit tests for gradlew_retry.py."""
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradlew_retry


SAMPLE_429 = """\
> Task :laya-java:compileJava FAILED
FAILURE: Build failed with an exception.
* What went wrong:
Execution failed for task ':laya-java:compileJava'.
> Could not resolve all files for configuration ':laya-java:compileClasspath'.
   > Could not download onnxruntime-1.20.0.jar (com.microsoft.onnxruntime:onnxruntime:1.20.0)
      > Could not get resource 'https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar'.
         > Could not GET 'https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar'. Received status code 429 from server: Too Many Requests
"""


class GradlewRetryTest(unittest.TestCase):
    def test_detects_maven_central_429(self):
        self.assertTrue(gradlew_retry.is_transient_download_error(SAMPLE_429))

    def test_ignores_real_compile_or_test_failures(self):
        compile_err = "error: cannot find symbol\n429 tests failed\n"
        self.assertFalse(gradlew_retry.is_transient_download_error(compile_err))

        test_mentions_429 = "AssertionFailedError: expected 200 but got Received status code 429\n"
        self.assertFalse(gradlew_retry.is_transient_download_error(test_mentions_429))

    def test_does_not_retry_non_transient_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = os.path.join(tmp, "count")
            script = (
                f"p = {counter!r}; "
                "n = int(open(p).read()) + 1 if __import__('os').path.exists(p) else 1; "
                "open(p, 'w').write(str(n)); "
                "import sys; sys.stderr.write('compile error\\n'); sys.exit(2)"
            )
            sleeps = []
            rc = gradlew_retry.run_with_retries(
                [sys.executable, "-c", script],
                attempts=4,
                initial_delay=1.0,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(rc, 2)
            with open(counter, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "1")
            self.assertEqual(sleeps, [])

    def test_retries_transient_429_and_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = os.path.join(tmp, "count")
            script = (
                f"p = {counter!r}; "
                "n = int(open(p).read()) + 1 if __import__('os').path.exists(p) else 1; "
                "open(p, 'w').write(str(n)); "
                "import sys; "
                f"sys.stderr.write({SAMPLE_429!r}) if n < 3 else sys.stdout.write('ok\\n'); "
                "sys.exit(1 if n < 3 else 0)"
            )
            sleeps = []
            rc = gradlew_retry.run_with_retries(
                [sys.executable, "-c", script],
                attempts=4,
                initial_delay=5.0,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(rc, 0)
            with open(counter, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "3")
            self.assertEqual(sleeps, [5.0, 10.0])

    def test_exhausts_retries_and_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = os.path.join(tmp, "count")
            script = (
                f"p = {counter!r}; "
                "n = int(open(p).read()) + 1 if __import__('os').path.exists(p) else 1; "
                "open(p, 'w').write(str(n)); "
                f"import sys; sys.stderr.write({SAMPLE_429!r}); sys.exit(1)"
            )
            sleeps = []
            rc = gradlew_retry.run_with_retries(
                [sys.executable, "-c", script],
                attempts=3,
                initial_delay=2.0,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(rc, 1)
            with open(counter, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "3")
            self.assertEqual(sleeps, [2.0, 4.0])

    def test_buffer_stdout_emits_only_successful_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = os.path.join(tmp, "count")
            script = (
                f"p = {counter!r}; "
                "n = int(open(p).read()) + 1 if __import__('os').path.exists(p) else 1; "
                "open(p, 'w').write(str(n)); "
                "import sys; "
                f"(sys.stdout.write('partial\\n'), sys.stderr.write({SAMPLE_429!r}), sys.exit(1)) "
                "if n == 1 else (sys.stdout.write('clean-tree\\n'), sys.exit(0))"
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "gradlew_retry.py"),
                    "--attempts",
                    "3",
                    "--initial-delay",
                    "0",
                    "--buffer-stdout",
                    "--",
                    sys.executable,
                    "-c",
                    script,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "clean-tree\n")
            self.assertIn("retrying in 0s", proc.stderr)


if __name__ == "__main__":
    unittest.main()
