# SPDX-License-Identifier: Apache-2.0
"""One immutable routing decision shared by model imports, cache allocation and MTP."""
import os

TP = int(os.getenv("QWEN4_TP", "2"))
PATH = os.getenv("QWEN4_PATH", "tp2" if TP == 2 else "generic")
if TP < 2 or PATH not in ("tp2", "generic") or (PATH == "tp2" and TP != 2):
    raise ValueError("Invalid 310P Qwen4 execution path")
OPTIMIZED = PATH == "tp2"
