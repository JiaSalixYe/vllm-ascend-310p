# SPDX-License-Identifier: Apache-2.0
"""Audit a single, intentionally stopped vLLM service log without suppressing errors."""
import argparse
from pathlib import Path
import re
import sys


# The pinned AsyncMPClient can notify an output handler after the engine has
# drained and stopped. Only recognize that specific traceback, in that order.
_DRAIN = (
    "API server: shutdown triggered",
    "EngineCore: request processing complete",
    "MPClient: engine manager stopped",
)
_HANDLER = re.compile(r"\[async_llm\.py:\d+\]\s+(.*)")
_TRACE = (
    r"AsyncLLM output_handler failed\.",
    r"Traceback \(most recent call last\):",
    r'File ".*?/async_llm.py", line \d+, in output_handler',
    r"outputs = await engine_core\.get_output_async\(\)",
    r"\^+",
    r'File ".*?/core_client.py", line \d+, in get_output_async',
    r"raise self\._format_exception\(outputs\) from None",
    r"vllm\.v1\.engine\.exceptions\.EngineDeadError: EngineCore encountered an issue\..*",
)


def check_shutdown(lines, exit_code):
    """Return a warning for the known cancellation race or fail closed."""
    if exit_code != 0:
        raise ValueError(f"Server exited with code {exit_code}")
    phase = trace = 0
    complete = False
    for number, line in enumerate(lines, 1):
        for step, marker in enumerate(_DRAIN):
            if marker in line:
                if step != phase or complete:
                    raise ValueError(f"Unexpected shutdown order at line {number}")
                phase += 1
        if "Application shutdown complete." in line:
            if phase != len(_DRAIN) or complete:
                raise ValueError(f"Unexpected application exit at line {number}")
            complete = True
        if re.search(r"\b(?:ERROR|CRITICAL|FATAL|EngineDeadError|Traceback)\b|EngineCore encountered a fatal error", line):
            match = _HANDLER.search(line)
            if (phase != len(_DRAIN) or complete or not match or trace >= len(_TRACE)
                    or not re.fullmatch(_TRACE[trace], match[1].strip())):
                raise ValueError(f"Unexpected service error at line {number}")
            trace += 1
    if phase != len(_DRAIN) or not complete or trace not in (0, len(_TRACE)):
        raise ValueError("Incomplete shutdown or traceback")
    return bool(trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--exit-code", type=int, required=True, help="Exit status of vLLM itself")
    args = parser.parse_args()
    try:
        with args.log.open() as source:
            if check_shutdown(source, args.exit_code):
                print("Warning: output handler reported EngineDeadError after drain and engine stop",
                      file=sys.stderr)
            else:
                print("Clean shutdown")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
