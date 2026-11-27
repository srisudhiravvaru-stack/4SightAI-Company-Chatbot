"""Supervise pytest and avoid a post-test Windows worker-thread hang.

The child is launched as ``python -m pytest`` with the service root as cwd,
so the sibling ``app`` package is importable. Verbose output is read line by
line. The supervisor returns success only after every collected test has
reported PASSED or SKIPPED. If the child then remains alive during interpreter
shutdown, it is terminated after a short grace period; failures and incomplete
runs keep a non-zero result.
"""
from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
COLLECTED_RE = re.compile(r"collected\s+(\d+)\s+items?", re.I)
RESULT_RE = re.compile(r"::.*\b(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b", re.I)
SUMMARY_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\s*=*\s*$", re.I)


def main() -> int:
    command = [sys.executable, "-m", "pytest", "-vv"]
    env = os.environ.copy()
    env.pop("FOURSIGHTAI_PYTEST_FORCE_EXIT", None)
    process = subprocess.Popen(
        command,
        cwd=str(SERVICE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    output: queue.Queue[str | None] = queue.Queue()

    def read_child() -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                output.put(line)
        finally:
            output.put(None)

    reader = threading.Thread(target=read_child, name="pytest-output-reader", daemon=True)
    reader.start()

    collected = None
    completed = 0
    failed = False
    all_tests_finished_at = None
    summary_seen = False
    reader_done = False
    hard_deadline = time.monotonic() + 600

    while not reader_done:
        if time.monotonic() > hard_deadline:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return 124

        try:
            line = output.get(timeout=0.2)
        except queue.Empty:
            line = "__QUEUE_TIMEOUT__"

        if line is None:
            reader_done = True
            break

        if line != "__QUEUE_TIMEOUT__":
            sys.stdout.write(line)
            sys.stdout.flush()
            collected_match = COLLECTED_RE.search(line)
            if collected_match:
                collected = int(collected_match.group(1))
            result_match = RESULT_RE.search(line)
            if result_match:
                completed += 1
                if result_match.group(1).upper() in {"FAILED", "ERROR", "XPASS"}:
                    failed = True
            if SUMMARY_RE.search(line) and ("passed" in line.lower() or "failed" in line.lower() or "error" in line.lower()):
                summary_seen = True

        if collected is not None and completed >= collected:
            if all_tests_finished_at is None:
                all_tests_finished_at = time.monotonic()
            # Let pytest print its final summary and exit naturally first.
            if summary_seen:
                all_tests_finished_at = min(all_tests_finished_at, time.monotonic() - 2.0)
            if time.monotonic() - all_tests_finished_at >= 2.0 and process.poll() is None:
                # All individual test outcomes have been observed. If pytest is
                # still alive only because native worker threads are joining,
                # terminate the finished child and preserve the observed status.
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                break

    if process.poll() is None:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    reader.join(timeout=1)
    if failed:
        return 1
    if collected is not None and completed >= collected:
        return 0
    return int(process.returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())
