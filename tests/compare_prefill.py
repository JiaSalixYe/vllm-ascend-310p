# SPDX-License-Identifier: Apache-2.0
"""Offline audit of paired P54, P85 and P96 traces. No model, tokenizer, Docker or device access."""
import argparse
import json
import math
from pathlib import Path

CASES = ("before", "4095", "4096", "4097", "49152", "single", "multi", "sum",
         "chatsingle16", "chatmulti16", "chatsum16", "chatmulti64", "after")


def align(lines, rows):
    """Associate target logits with committed tokens, replacing rejected MTP rows."""
    outputs = {tag: [None] * len(row["ids"]) for tag, row in rows.items()}
    pending = []
    for line in lines:
        if line.startswith("P47_RAW "):
            pending.append(json.loads(line[8:]))
        elif line.startswith("P47_POS "):
            _, tag, prompt, end, _, count = line.split()
            if int(count) != len(pending) or not pending or int(prompt) != rows[tag]["input"]:
                raise ValueError(f"{tag}: inconsistent position metadata")
            for i, (owner, digest, ids, values, finite) in enumerate(pending):
                if (owner != tag or finite != 248320 or len(bytes.fromhex(digest)) != 32
                        or len(ids) != 5 or len(values) != 5 or not all(map(math.isfinite, values))):
                    raise ValueError(f"{tag}: malformed logits record")
                # Ignore intermediate prefill chunks and the unused last draft.
                pos = int(end) - int(prompt) - len(pending) + 1 + i
                if 0 <= pos < len(outputs[tag]):
                    outputs[tag][pos] = (digest, ids, values)
            pending.clear()
    if pending:
        raise ValueError("Missing final position record")
    for tag, aligned in outputs.items():
        if not aligned or None in aligned:
            raise ValueError(f"{tag}: incomplete target logits")
        for pos, (_, top, _) in enumerate(aligned):
            if top[0] != rows[tag]["ids"][pos]:
                raise ValueError(f"{tag}: greedy mismatch at token {pos + 1}")
    return outputs


def audit(folder):
    rows = {}
    perf = {256: {}, 4096: {}}
    lines = (folder / "model.jsonl").read_text().splitlines()
    if not lines or lines[-1] != "P47_DONE pv49":
        raise ValueError("Incomplete P54 trace")
    for line in lines:
        if line.startswith("P47_ROW "):
            tag, row = json.loads(line[8:])
            if tag in rows or not row["cache"] or any(float(x.split()[-1]) != 0 for x in row["cache"]):
                raise ValueError(f"{tag}: duplicate request or cache not idle")
            rows[tag] = row
        elif line.startswith('{"size":'):
            run = json.loads(line)
            if run["size"] == 65536:
                ids = run["generated"]
                modes = perf[len(ids)]
                if run["mode"] in modes:
                    raise ValueError("Duplicate timing run")
                modes[run["mode"]] = (run["prompt_sha256"], ids, run["chunks"])
    for modes in perf.values():
        if set(modes) != {"reference64", "pipe53", "tune64"} or len(set(x[0] for x in modes.values())) != 1:
            raise ValueError("Expected identical performance prompts")
        if any(x != modes["tune64"] for x in modes.values()):
            raise ValueError("Expected matching P52/P53/P54 performance IDs")
    if list(rows) != [mode + "-" + case for mode in ("base", "fusion") for case in CASES]:
        raise ValueError("Incomplete or reordered P54 accuracy suite")
    with (folder / "model.log").open() as log:
        logits = align(log, rows)
    fields = ("prompt_sha256", "input", "budget", "ids", "top", "finish", "answer_ok", "accept")

    def compare(a, b):
        for key in fields:
            if rows[a][key] != rows[b][key]:
                raise ValueError(f"{a} vs {b}: {key} differs")
        for pos, (x, y) in enumerate(zip(logits[a], logits[b])):
            if x != y:
                raise ValueError(f"{a} vs {b}: logits differ at token {pos + 1}")

    for case in CASES:
        compare("base-" + case, "fusion-" + case)
    for mode in ("base", "fusion"):
        compare(mode + "-before", mode + "-after")
    scored = [rows["fusion-" + case] for case in CASES if not case.isdigit()]
    total = sum(len(logits["fusion-" + case]) for case in CASES)
    print(f"Matching target rows {total}, performance IDs {sum(perf)}, idle requests {len(rows)}")
    print(f"Strict answers {sum(row['answer_ok'] for row in scored)}/{len(scored)} (reported separately)")


def trace_delta(a, b):
    """Preserve extra forward passes after EOS separately from content drift."""
    changed = [i for i, (x, y) in enumerate(zip(a, b), 1) if x != y]
    return changed, len(b) - len(a)


def audit_p85(folder, p96=False):
    from collections import defaultdict

    raw = defaultdict(list)
    fork_lines = []
    with (folder / "suite.log").open() as log:
        for line in log:
            if line.startswith(("P47_POS fork", 'P47_RAW ["fork')):
                fork_lines.append(line)
            if not line.startswith("P47_RAW "):
                continue
            tag, digest, ids, values, finite = json.loads(line[8:])
            if (finite != 248320 or len(bytes.fromhex(digest)) != 32 or len(ids) != 5
                    or len(values) != 5 or not all(map(math.isfinite, values))):
                raise ValueError(f"Invalid logits for {tag}")
            raw[tag].append((digest, ids, values))

    groups = defaultdict(list)
    lines = (folder / "suite.jsonl").read_text().splitlines()
    if (not lines or lines.count("P67_DONE") != 1 or lines[-1] != ("P96_DONE" if p96 else "P67_DONE")):
        raise ValueError("Incomplete suite")
    repeats = []
    forks = {}
    if p96 and (len(raw) != 64 or sum(map(len, raw.values())) != 4893):
        raise ValueError("Incomplete P96 logits")
    for line in lines:
        if line.startswith("P58_ANSWER "):
            _, label, mode, data = line.split(" ", 3)
            key, route = label.split("-")
            name, index = key.split(".")
            tag = label + "-" + mode
            if int(index) != len(groups[name]) or mode != route.split("_")[0]:
                raise ValueError(f"Unexpected run order for {tag}")
            row = json.loads(data)
            if not row["prompt_sha256"] or len(row["top"]) != len(row["ids"]):
                raise ValueError(f"Incomplete response for {tag}")
        elif line.startswith("P67_PREFIX "):
            tag, length, ids, top, text, finish = json.loads(line[11:])
            name, route = tag.split("-")
            row = dict(input=length, ids=ids, top=top, text=text, finish=finish)
            forks[tag] = row
        elif line.startswith("P96_REPEAT "):
            _, tag, data = line.split(" ", 2)
            index = len(repeats)
            mode = "base_base" if index % 4 in (0, 3) else "select_fused"
            if not p96 or tag != f"recheck{index}-{mode}" or tag not in raw:
                raise ValueError("Unexpected repeat")
            repeats.append((json.loads(data), raw.pop(tag)))
            continue
        else:
            continue
        if not row["ids"] or len(raw[tag]) < len(row["ids"]):
            raise ValueError(f"Missing logits for {tag}")
        groups[name].append((route, row, raw.pop(tag)))

    edges = {f"edge{n}" for n in (1024, 4095, 4096, 4097, 8192, 8193)}
    tasks = {prefix + task for prefix in ("raw4", "raw16", "chat16") for task in ("single", "multi", "sum")}
    expected = edges | tasks | {"before", "extract", "code", "long", "after", "fork0", "fork1"}
    if raw or set(groups) != expected:
        raise ValueError("Unexpected P85 coverage")
    failures = common = changed = comparisons = 0
    for name, runs in groups.items():
        order = ["base_base", "select_fused"]
        if name in ("edge4095", "edge4096", "edge4097", "edge8193"):
            order = [order[0], *order, *reversed(order)]
        if [run[0] for run in runs] != order:
            raise ValueError(f"Missing control or candidate for {name}")
        _, ref, control = runs[0]
        for index, (_, row, logits) in enumerate(runs[1:], 1):
            comparisons += 1
            diff, length_delta = trace_delta(control, logits)
            common += min(len(control), len(logits))
            changed += len(diff)
            fields = sorted(k for k in ref.keys() | row.keys() if k not in ref or k not in row or ref[k] != row[k])
            if fields or diff or length_delta:
                failures += 1
                print(f"{name}[{index}] fields={fields} changed={len(diff)} first={next(iter(diff), None)} "
                      f"rows={len(control)}/{len(logits)}")
    if p96:
        if len(repeats) != 8:
            raise ValueError("Missing P96 repeats")
        for i, repeat in enumerate(repeats):
            if repeat != groups["chat16single"][0][1:]:
                failures += 1
                print(f"Recheck {i} changed")
        aligned = align(fork_lines, forks)
        for route in ("base_base", "select_fused"):
            a, b = "fork0-" + route, "fork1-" + route
            if (forks[a]["input"] + 1 != forks[b]["input"] or len(aligned[a]) != 16
                    or len(aligned[b]) < 15 or aligned[a][1:] != aligned[b][:15]
                    or any(forks[a][k][1:] != forks[b][k][:15] for k in ("ids", "top"))):
                failures += 1
                print(f"Continued prefix changed for {route}")
        print("Checked 8 repeats and 2 continued prefixes")
    if groups["before"] != groups["after"]:
        failures += 1
        print("Short probe changed after long requests")
    print(f"{comparisons} comparisons, {common-changed}/{common} shared rows match, {failures} strict failures")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing paired experiment traces")
    parser.add_argument("--suite", choices=("p54", "p85", "p96"), default="p54")
    args = parser.parse_args()
    if args.suite in ("p85", "p96"):
        raise SystemExit(1 if audit_p85(args.folder, args.suite == "p96") else 0)
    audit(args.folder)
