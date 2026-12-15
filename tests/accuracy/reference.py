# SPDX-License-Identifier: Apache-2.0
"""Small scalar oracles for future kernel differential tests, no device imports."""
import math
import struct


def fp16(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def hc_gate(values, gates):
    """One column of the four-way HC sigmoid mixer."""
    if len(values) != 4 or len(gates) != 4:
        raise ValueError("HC requires four streams")
    total = 0.0
    for value, gate in zip(values, gates):
        exp = math.exp(-abs(gate))
        total += value * ((1 if gate >= 0 else exp) / (1 + exp))
    return fp16(total / 4)


def ple_id(tokens, multipliers, eos, size, offset):
    """One head. Tokens end at the current position, multipliers start there."""
    if not tokens or len(tokens) < len(multipliers) or not multipliers:
        raise ValueError("Provide a complete n-gram including its left context")
    result = 0
    crossed = False
    for i, (token, weight) in enumerate(zip(reversed(tokens), multipliers)):
        result ^= (eos if crossed else token) * weight
        if i and token == eos:
            crossed = True
    signed = (result + 2**63) % 2**64 - 2**63
    return signed % size + offset


def gdn_step(state, key, value, query, beta, decay):
    """One value row with pre-scaled query and scalar decay. Keep the FP16 checkpoint."""
    if not state or len(state) != len(key) or len(key) != len(query):
        raise ValueError("GDN row length mismatch")
    decayed = [s * decay for s in state]
    delta = beta * (value - sum(s * k for s, k in zip(decayed, key)))
    updated = [s + delta * k for s, k in zip(decayed, key)]
    return [fp16(x) for x in updated], fp16(sum(x * q for x, q in zip(updated, query)))


def check_selection(scores, selected, count):
    """Tied scores may choose different IDs but cannot drop a strictly higher score."""
    if not 0 < count <= len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid QSA input")
    if len(selected) != count or len(set(selected)) != count or any(
        type(i) is not int or not 0 <= i < len(scores) for i in selected
    ):
        raise ValueError("Invalid QSA group IDs")
    if sorted(scores[i] for i in selected) != sorted(scores)[-count:]:
        raise ValueError("Wrong QSA selection")


def check_values(actual, expected, *, atol, rtol, max_abs, max_bad_fraction=0.0):
    """Compare a flat float row. Require both pointwise coverage and a hard error cap."""
    if not actual or len(actual) != len(expected):
        raise ValueError("Empty or mismatched output")
    limits = (atol, rtol, max_abs, max_bad_fraction)
    if not all(math.isfinite(v) and v >= 0 for v in limits) or max_bad_fraction >= 1:
        raise ValueError("Invalid tolerances")
    bad = 0
    worst = (-1, 0)
    for index, (got, want) in enumerate(zip(actual, expected)):
        error = abs(float(got) - float(want))
        if not math.isfinite(error):
            raise ValueError(f"Nonfinite error at index {index}")
        if error > atol + rtol * abs(want):
            bad += 1
        if error > worst[0]:
            worst = error, index
    if worst[0] > max_abs or bad / len(actual) > max_bad_fraction:
        raise ValueError(f"Outliers {bad}/{len(actual)}, max error {worst[0]} at index {worst[1]}")
    return bad, worst[0]


def check_cache(before, after, expected_writes, **limits):
    """Check physical FP16 rows stored as immutable little-endian bytes.

    expected_writes maps physical row IDs to independent reference float vectors.
    All other rows must retain every bit of the pre-dispatch snapshot.
    """
    if not before or len(before) != len(after):
        raise ValueError("Empty or mismatched cache")
    if any(type(i) is not int or not 0 <= i < len(before) for i in expected_writes):
        raise ValueError("Invalid physical row")
    width = len(before[0])
    if not width or width % 2:
        raise ValueError("Invalid FP16 row width")
    for row, (old, new) in enumerate(zip(before, after)):
        if any(type(data) is not bytes or len(data) != width for data in (old, new)):
            raise ValueError(f"Invalid snapshot at row {row}")
        if row not in expected_writes:
            if new != old:
                raise ValueError(f"Unexpected write at row {row}")
            continue
        values = struct.unpack(f"<{width // 2}e", new)
        try:
            check_values(values, expected_writes[row], **limits)
        except ValueError as exc:
            raise ValueError(f"Cache row {row}: {exc}") from exc
