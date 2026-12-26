#!/usr/bin/env python3
"""Run a Gradle command, retrying only on transient repository download errors.

Maven Central intermittently answers GitHub Actions runners with HTTP 429
("Too Many Requests") when downloading artifacts such as onnxruntime-1.20.0.jar
on a cold cache. Gradle 8.10.2 does not retry 429 responses and fails the build
immediately.

This wrapper streams the command's output and retries with exponential backoff
only when the command exits non-zero AND its output contains both a Gradle
dependency-download failure marker and a transient HTTP/network status (429,
502, 503, 504, or connection/read timeout). Real compile errors, -Werror
warnings, and test failures exit immediately on the first attempt.
"""
import argparse
import re
import subprocess
import sys
import threading
import time

_DOWNLOAD_CONTEXT = re.compile(
    r"Could not (?:download |get resource |GET |HEAD |resolve )",
)
_TRANSIENT_CAUSE = re.compile(
    r"Received status code (?:429|502|503|504)\b"
    r"|Too Many Requests"
    r"|Connection reset"
    r"|Read timed out"
    r"|Connect timed out"
    r"|Remote host terminated the handshake",
)


def is_transient_download_error(output: str) -> bool:
    """Return True only when Gradle failed while downloading an artifact due to a transient error."""
    return bool(_DOWNLOAD_CONTEXT.search(output) and _TRANSIENT_CAUSE.search(output))


def _pump(stream, sink, captured: list[bytes], buffer_only: bool) -> None:
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            captured.append(chunk)
            if not buffer_only:
                sink.write(chunk)
                sink.flush()
    finally:
        stream.close()


def run_with_retries(
    cmd: list[str],
    attempts: int = 4,
    initial_delay: float = 15.0,
    buffer_stdout: bool = False,
    sleep_fn=time.sleep,
) -> int:
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    if initial_delay < 0:
        raise ValueError("initial_delay must be >= 0")

    delay = initial_delay
    for attempt in range(1, attempts + 1):
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        t_out = threading.Thread(
            target=_pump,
            args=(proc.stdout, sys.stdout.buffer, out_chunks, buffer_stdout),
        )
        t_err = threading.Thread(
            target=_pump,
            args=(proc.stderr, sys.stderr.buffer, err_chunks, False),
        )
        t_out.start()
        t_err.start()
        rc = proc.wait()
        t_out.join()
        t_err.join()

        if rc == 0:
            if buffer_stdout and out_chunks:
                sys.stdout.buffer.write(b"".join(out_chunks))
                sys.stdout.buffer.flush()
            return 0

        combined = (b"".join(out_chunks) + b"\n" + b"".join(err_chunks)).decode(
            "utf-8", errors="replace"
        )
        if attempt < attempts and is_transient_download_error(combined):
            print(
                f"gradlew_retry: attempt {attempt}/{attempts} failed with a transient "
                f"repository download error (exit {rc}); retrying in {delay:g}s...",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(delay)
            delay *= 2
            continue

        if buffer_stdout and out_chunks:
            sys.stdout.buffer.write(b"".join(out_chunks))
            sys.stdout.buffer.flush()
        return rc

    return 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Retry a Gradle command only on transient repository download errors."
    )
    parser.add_argument("--attempts", type=int, default=4, help="Total attempts (default: 4)")
    parser.add_argument(
        "--initial-delay",
        type=float,
        default=15.0,
        help="Initial backoff delay in seconds, doubled per retry (default: 15)",
    )
    parser.add_argument(
        "--buffer-stdout",
        action="store_true",
        help="Buffer stdout and emit it only on success or the final attempt (safe for pipes)",
    )
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --)")
    args = parser.parse_args(argv)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("missing command to execute")

    return run_with_retries(
        cmd,
        attempts=args.attempts,
        initial_delay=args.initial_delay,
        buffer_stdout=args.buffer_stdout,
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
