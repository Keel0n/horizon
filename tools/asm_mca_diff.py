#!/usr/bin/env python3
"""Advisory base-vs-head assembly diff and llvm-mca pipeline estimate.

    python3 tools/asm_mca_diff.py horizon-simd
    python3 tools/asm_mca_diff.py horizon-simd --base origin/main --format md
    python3 tools/asm_mca_diff.py horizon-simd --single --format json

Builds a crate's library assembly for the current tree and, unless `--single` is given, for a
detached worktree of `--base` (default: the merge-base with origin/main). Each build uses its own
temporary CARGO_TARGET_DIR, and llvm-mca runs only on the extracted innermost loops (or whole
functions of at most 250 instructions). Missing llvm-mca or a failed cross-target build is reported
as a note and skipped. The tool is advisory: it always exits 0 after a completed diff.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CPUS_X86 = ("skylake", "znver4")
DEFAULT_CPUS_ARM = ("cortex-a55", "apple-m1", "neoverse-v1")
ALL_CPUS = DEFAULT_CPUS_X86 + DEFAULT_CPUS_ARM
RUST_HASH = re.compile(r"::h[0-9a-f]{16}$")
LABEL = re.compile(r"^([.$A-Za-z_][\w.$@]*):\s*$")
LOCAL_LABEL = re.compile(r"[.$A-Za-z_][\w.$@]*")
ARM_BRANCH = re.compile(r"^(?:b(?:\.[a-z]+)?|cb?n?[zb]|tbz|tbnz)$")
FMA = ("vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "fmadd", "fmsub", "fnmadd", "fnmsub",
       "fmla", "fmls")
CALLS = ("call", "callq", "bl", "blr", "blx")
VECTOR_WIDTHS = ("zmm", "ymm", "xmm", "neon")


@dataclass
class Instruction:
    mnemonic: str
    operands: str
    line: str


@dataclass
class SymbolAsm:
    name: str
    items: list[tuple[str, object]] = field(default_factory=list)

    @property
    def instructions(self) -> list[Instruction]:
        return [value for kind, value in self.items if kind == "insn"]


@dataclass
class Loop:
    label: str
    instructions: list[Instruction] = field(default_factory=list)


def _add_note(notes: list[str] | None, message: str) -> None:
    if notes is not None and message not in notes:
        notes.append(message)


def _strip_comment(line: str) -> str:
    line = line.split("//", 1)[0].rstrip()
    return "" if line.lstrip().startswith("#") else line


def parse_asm(text: str, target: str | None = None) -> dict[str, SymbolAsm]:
    """Split assembly into its top-level labels and their instructions."""
    symbols: dict[str, SymbolAsm] = {}
    current: SymbolAsm | None = None
    lowered = (target or "").lower()
    macho = "apple" in lowered or "darwin" in lowered or "macho" in lowered
    for raw in text.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        label = LABEL.match(line)
        if label:
            name = label[1]
            local = name.startswith(".L") or (macho and name[0] in "Ll")
            if not name.startswith(".") and not local:
                current = symbols.setdefault(name, SymbolAsm(name))
            elif current is not None and local:
                current.items.append(("label", name))
            continue
        if line.startswith(".") or current is None:
            continue
        parts = line.split(None, 1)
        current.items.append(("insn", Instruction(parts[0].lower(),
                                                  parts[1].strip() if len(parts) > 1 else "", line)))
    return symbols


def strip_rust_hash(name: str) -> str:
    return RUST_HASH.sub("", name.strip())


def canonical_name(raw: str, demangled: str | None = None) -> str:
    return strip_rust_hash(demangled if demangled is not None else raw)


class Demangler:
    """Resolve raw symbol names through llvm-cxxfilt when it is installed."""

    def __init__(self, tool: str | None = None, notes: list[str] | None = None):
        self.tool = shutil.which("llvm-cxxfilt") if tool is None else tool
        self.notes = notes
        if notes is not None and not self.tool:
            _add_note(notes, "llvm-cxxfilt not found; symbol names stay raw")

    def map(self, names: list[str]) -> dict[str, str]:
        unique = list(dict.fromkeys(name for name in names if name))
        identity = {name: name for name in unique}
        if not self.tool or not unique:
            return identity
        try:
            result = subprocess.run([self.tool], input="\n".join(unique) + "\n",
                                    capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            _add_note(self.notes, "llvm-cxxfilt timed out; symbol names stay raw")
            return identity
        except OSError as error:
            _add_note(self.notes, f"cannot run llvm-cxxfilt: {error}")
            return identity
        lines = result.stdout.splitlines()
        if result.returncode or len(lines) != len(unique):
            _add_note(self.notes, "llvm-cxxfilt failed; symbol names stay raw")
            return identity
        return dict(zip(unique, lines))


def _is_branch(mnemonic: str) -> bool:
    if mnemonic.startswith("j"):
        return True
    return bool(ARM_BRANCH.match(mnemonic)) and mnemonic not in ("bl", "blr", "blx")


def _loop_candidates(items: list[tuple[str, object]]) -> list[tuple[str, int, int, list[Instruction]]]:
    labels: dict[str, int] = {}
    instruction_at: list[Instruction | None] = []
    for kind, value in items:
        if kind == "label":
            labels[value] = len(instruction_at)
        else:
            instruction_at.append(value)
    candidates: list[tuple[str, int, int, list[Instruction]]] = []
    for end, instruction in enumerate(instruction_at):
        if instruction is None or not _is_branch(instruction.mnemonic):
            continue
        tokens = LOCAL_LABEL.findall(instruction.operands)
        target = next((token for token in reversed(tokens) if token in labels), None)
        if target is None or labels[target] >= end:
            continue
        body = [inst for inst in instruction_at[labels[target]:end + 1] if inst is not None]
        candidates.append((target, labels[target], end, body))
    return candidates


def extract_loops(items: list[tuple[str, object]]) -> list[Loop]:
    """Innermost back-edge loops with at least four instructions."""
    candidates = _loop_candidates(items)
    latest: dict[int, tuple[str, int, int, list[Instruction]]] = {}
    for candidate in candidates:
        if candidate[1] not in latest or candidate[2] > latest[candidate[1]][2]:
            latest[candidate[1]] = candidate
    inner = [candidate for candidate in latest.values()
             if not any(other is not candidate and candidate[1] <= other[1] and other[2] <= candidate[2]
                        for other in latest.values())]
    return [Loop(label, body) for label, _start, _end, body in sorted(inner, key=lambda c: (c[1], c[2]))
            if len(body) >= 4]


def extract_all_loops(items: list[tuple[str, object]]) -> list[Loop]:
    """Every back-edge loop region, including short and outer loops."""
    return [Loop(label, body) for label, _start, _end, body in _loop_candidates(items)]


def _callee_name(operands: str) -> str | None:
    token = operands.strip().lstrip("*").split(",", 1)[0].strip().split()[0] if operands.strip() else ""
    token = re.sub(r"@(?:PLT|GOTPCREL(?:\(%rip\))?)$", "", token).strip("\"'")
    if not token or "(" in token or token.startswith("%") or re.fullmatch(r"(?:[re]?[abcd]x|w\d+|x\d+|r\d+|sp)", token):
        return None
    return token


def _reported_callee(instruction: Instruction, labels: set[str]) -> str | None:
    if instruction.mnemonic in CALLS:
        return _callee_name(instruction.operands)
    if instruction.mnemonic in ("jmp", "jmpq", "b"):
        name = _callee_name(instruction.operands)
        if name and not name.startswith(".") and name not in labels:
            return name
    return None


def _operand_parts(operands: str) -> list[str]:
    return [part.strip() for part in operands.split(",") if part.strip()]


def _immediate(part: str) -> int | None:
    match = re.fullmatch(r"[$#]?\s*(-?(?:0x[0-9a-fA-F]+|\d+))", part.strip())
    if not match:
        return None
    value = match[1]
    return int(value, 16) if value.lower().lstrip("-").startswith("0x") else int(value, 10)


def _stack_allocation(mnemonic: str, operands: str) -> int:
    parts = _operand_parts(operands)
    if not parts or not mnemonic.startswith(("sub", "add")):
        return 0
    att = any(part.startswith(("%", "$")) for part in parts)
    dest = parts[-1] if att else parts[0]
    if dest not in ("%rsp", "sp"):
        return 0
    immediate = None
    shift = 0
    for part in parts[:-1] if att else parts[1:]:
        match = re.fullmatch(r"lsl\s+#?(\d+)", part)
        if match:
            shift = int(match[1])
            continue
        if immediate is None:
            immediate = _immediate(part)
    if immediate is None:
        return 0
    value = immediate << shift if immediate >= 0 else immediate
    if mnemonic.startswith("sub"):
        return value if value > 0 else 0
    return -value if value < 0 else 0


def _sub_bound(mnemonic: str, operands: str) -> int | None:
    parts = _operand_parts(operands)
    if not parts or not mnemonic.startswith("sub"):
        return None
    if not any(part.startswith(("%", "$")) for part in parts):
        return None
    dest = parts[-1]
    if dest in ("%rsp", "sp") or not dest.startswith("%"):
        return None
    value = _immediate(parts[0])
    return value if value and value > 0 else None


def structural_metrics(instructions: list[Instruction], loops: list[Loop] | None = None,
                       callee=canonical_name, labels: set[str] | None = None,
                       vzeroupper_loops: list[Loop] | None = None) -> dict:
    vectors = {width: 0 for width in VECTOR_WIDTHS}
    traps = {"vzeroupper": 0, "vzeroupper_in_loop": 0, "vmaskmov": 0, "vgather": 0,
             "fma": 0, "popcnt_lzcnt": 0}
    callees: list[str] = []
    labels = labels or set()
    stack_frame = stack_slot_ops = calls = 0
    regions = loops if vzeroupper_loops is None else vzeroupper_loops
    loop_ids = {id(inst) for loop in regions or [] for inst in loop.instructions}
    pending_probe = None
    for instruction in instructions:
        mnemonic, operands = instruction.mnemonic, instruction.operands
        low = operands.lower()
        if "zmm" in low:
            vectors["zmm"] += 1
        elif "ymm" in low:
            vectors["ymm"] += 1
        elif "xmm" in low:
            vectors["xmm"] += 1
        elif re.search(r"\b[qv]\d+\b", low):
            vectors["neon"] += 1
        allocation = _stack_allocation(mnemonic, operands)
        if allocation:
            if (pending_probe is not None and id(instruction) in loop_ids
                    and mnemonic.startswith("sub") and pending_probe > allocation):
                stack_frame += pending_probe
            else:
                stack_frame += allocation
            if id(instruction) in loop_ids:
                pending_probe = None
        else:
            bound = _sub_bound(mnemonic, operands)
            if bound is not None:
                pending_probe = bound
        match = re.search(r"\[sp,\s*#-(\d+)\]", operands)
        if match:
            stack_frame += int(match[1])
        if "%rsp" in low or "[sp" in low:
            sp_adjust = mnemonic.startswith(("sub", "add")) and re.search(r"%rsp\s*$", operands) is not None
            arm_adjust = re.search(r"\[sp,\s*#-?\d+\]!|\[sp\],\s*#\d+", operands) is not None
            if not sp_adjust and not arm_adjust:
                stack_slot_ops += 1
        if mnemonic in CALLS:
            calls += 1
        if name := _reported_callee(instruction, labels):
            callees.append(callee(name))
        if mnemonic == "vzeroupper":
            traps["vzeroupper"] += 1
        if mnemonic.startswith(("vmaskmov", "vpmaskmov")):
            traps["vmaskmov"] += 1
        if mnemonic.startswith(("vgather", "vpgather")):
            traps["vgather"] += 1
        if mnemonic.startswith(FMA):
            traps["fma"] += 1
        if mnemonic.startswith(("popcnt", "lzcnt")):
            traps["popcnt_lzcnt"] += 1
    seen = set()
    for loop in regions or []:
        for instruction in loop.instructions:
            if id(instruction) in seen:
                continue
            seen.add(id(instruction))
            if instruction.mnemonic == "vzeroupper":
                traps["vzeroupper_in_loop"] += 1
    return {"instructions": len(instructions), "vectors": vectors, "stack_frame": stack_frame,
            "stack_slot_ops": stack_slot_ops, "calls": calls,
            "callees": sorted(set(callees)), "traps": traps}


def parse_mca_json(payload: str, instructions: int, iterations: int) -> dict | None:
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):
        return None
    regions = data.get("CodeRegions") if isinstance(data, dict) else None
    region = regions[0] if isinstance(regions, list) and regions else None
    summary = region.get("SummaryView") if isinstance(region, dict) else None
    if not isinstance(summary, dict):
        return None

    def number(*keys):
        for key in keys:
            value = summary.get(key, data.get(key))
            if isinstance(value, (int, float)):
                return float(value)
        return None

    throughput = number("BlockRThroughput", "Block RThroughput")
    ipc = number("IPC")
    uops_cycle = number("uOps Per Cycle", "uOpsPerCycle")
    total_cycles = number("TotalCycles", "Total Cycles")
    uops_iteration = round(uops_cycle / ipc * instructions, 2) if uops_cycle is not None and ipc else None
    return {"block_rthroughput": throughput, "ipc": ipc, "uops_per_iteration": uops_iteration,
            "total_cycles": total_cycles, "instructions": instructions, "iterations": iterations}


def run_mca(instructions: list[Instruction], cpu: str, iterations: int = 100,
            exe: str | None = None, triple: str | None = None,
            notes: list[str] | None = None) -> dict | None:
    executable = shutil.which("llvm-mca") if exe is None else exe
    if not executable:
        _add_note(notes, "llvm-mca not found; skipped pipeline estimates")
        return None
    text = "\n".join(inst.line for inst in instructions) + "\n"
    command = [executable]
    if triple:
        command.append(f"-mtriple={triple}")
    command += [f"-mcpu={cpu}", f"-iterations={iterations}", "--json", "-"]
    try:
        result = subprocess.run(command, input=text, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        _add_note(notes, f"llvm-mca timed out for cpu={cpu}")
        return None
    except OSError as error:
        _add_note(notes, f"cannot run llvm-mca: {error}")
        return None
    if result.returncode != 0:
        tail = (result.stderr.strip().splitlines() or ["llvm-mca failed"])[-1]
        _add_note(notes, f"llvm-mca failed for cpu={cpu}: {tail}")
        return None
    measured = parse_mca_json(result.stdout, len(instructions), iterations)
    if measured is None:
        _add_note(notes, f"llvm-mca returned no summary for cpu={cpu}")
    return measured


def cpus_for_target(triple: str, cpus: list[str] | tuple[str, ...] = ALL_CPUS,
                    notes: list[str] | None = None) -> list[str]:
    lowered = triple.lower()
    default = list(cpus) == list(ALL_CPUS)
    if lowered.startswith(("x86_64", "i686", "i586")):
        own, other = DEFAULT_CPUS_X86, DEFAULT_CPUS_ARM
    elif lowered.startswith(("aarch64", "arm")):
        own, other = DEFAULT_CPUS_ARM, DEFAULT_CPUS_X86
    else:
        return list(ALL_CPUS) if default else list(cpus)
    if default:
        return list(own)
    kept = []
    for cpu in cpus:
        if cpu in other:
            _add_note(notes, f"skipped cpu {cpu} for {triple}: belongs to another architecture")
        else:
            kept.append(cpu)
    return kept


def _merge_metrics(first: dict, second: dict) -> dict:
    return {
        "instructions": first["instructions"] + second["instructions"],
        "vectors": {key: first["vectors"][key] + second["vectors"][key] for key in VECTOR_WIDTHS},
        "stack_frame": first["stack_frame"] + second["stack_frame"],
        "stack_slot_ops": first["stack_slot_ops"] + second["stack_slot_ops"],
        "calls": first["calls"] + second["calls"],
        "callees": sorted(set(first["callees"]) | set(second["callees"])),
        "traps": {key: first["traps"][key] + second["traps"][key] for key in first["traps"]},
        "instances": first.get("instances", 1) + second.get("instances", 1),
    }


def analyze_assembly(text: str, demangler=None, cpus: list[str] | tuple[str, ...] = (),
                     mca_iterations: int = 100, mca_exe: str | None = None,
                     target: str | None = None, notes: list[str] | None = None) -> dict[str, dict]:
    symbols = parse_asm(text, target)
    raw_names = list(symbols)
    for symbol in symbols.values():
        local_labels = {value for kind, value in symbol.items if kind == "label"}
        for instruction in symbol.instructions:
            if name := _reported_callee(instruction, local_labels):
                raw_names.append(name)
    mapping = demangler.map(raw_names) if demangler is not None else {name: name for name in raw_names}

    def resolve(name: str) -> str:
        return canonical_name(name, mapping.get(name, name))

    reports: dict[str, dict] = {}
    for raw, symbol in symbols.items():
        loops = extract_loops(symbol.items)
        all_loops = extract_all_loops(symbol.items)
        local_labels = {value for kind, value in symbol.items if kind == "label"}
        metrics = structural_metrics(symbol.instructions, loops, callee=resolve,
                                     labels=local_labels, vzeroupper_loops=all_loops)
        metrics["instances"] = 1
        mca: dict[str, dict] = {}
        if cpus:
            samples = [(f"loop {loop.label}", loop.instructions) for loop in loops]
            if not samples and len(symbol.instructions) <= 250:
                samples = [("function", symbol.instructions)]
            for label, body in samples:
                for cpu in cpus:
                    measured = run_mca(body, cpu, mca_iterations, mca_exe, triple=target, notes=notes)
                    if measured is not None:
                        measured.update({"loop": label, "cpu": cpu})
                        mca[f"{label}@{cpu}"] = measured
        name = resolve(raw)
        loops_info = [{"label": loop.label, "instructions": len(loop.instructions)} for loop in loops]
        if name not in reports:
            reports[name] = {"metrics": metrics, "loops": loops_info, "mca": mca}
        else:
            reports[name]["metrics"] = _merge_metrics(reports[name]["metrics"], metrics)
            reports[name]["loops"].extend(loops_info)
            for key, value in mca.items():
                report_key, index = key, 2
                while report_key in reports[name]["mca"]:
                    report_key = f"{key}#{index}"
                    index += 1
                reports[name]["mca"][report_key] = value
    return reports


def callee_flags(name: str) -> list[str]:
    lowered = name.lower()
    flags = []
    if "panic" in lowered or "slice_index_fail" in lowered:
        flags.append("panic")
    if any(token in lowered for token in ("alloc", "rawvec", "do_reserve", "__rust_alloc")):
        flags.append("alloc")
    if re.search(r"(?<![A-Za-z0-9_])horizon_simd::", name):
        flags.append("uninlined_horizon_simd")
    return flags


def _metric_delta(before: dict, after: dict) -> dict:
    delta = {key: after.get(key, 0) - before.get(key, 0)
             for key in ("instructions", "stack_frame", "stack_slot_ops", "calls")}
    delta["instances"] = after.get("instances", 1) - before.get("instances", 1)
    delta["vectors"] = {key: after["vectors"][key] - before["vectors"][key] for key in VECTOR_WIDTHS}
    delta["traps"] = {key: after["traps"][key] - before["traps"][key] for key in before["traps"]}
    return delta


def _mca_samples(mca: dict) -> dict:
    labels = []
    for value in mca.values():
        label = value.get("loop")
        if label not in labels:
            labels.append(label)
    samples = {}
    for value in mca.values():
        key = (labels.index(value.get("loop")), value.get("cpu"))
        samples[key] = tuple(value.get(field) for field in (
            "block_rthroughput", "ipc", "uops_per_iteration", "total_cycles",
            "instructions", "iterations"))
    return samples


def _mca_changed(before: dict, after: dict) -> bool:
    base_samples = _mca_samples(before)
    head_samples = _mca_samples(after)
    common = set(base_samples) & set(head_samples)
    return any(base_samples[key] != head_samples[key] for key in common)


def diff_reports(base: dict[str, dict], head: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    for name in sorted(set(base) | set(head)):
        before, after = base.get(name), head.get(name)
        if before is None:
            rows.append({"symbol": name, "status": "added", "metrics": after["metrics"],
                         "base_mca": {}, "mca": after.get("mca", {})})
        elif after is None:
            rows.append({"symbol": name, "status": "removed", "metrics": before["metrics"],
                         "base_mca": before.get("mca", {}), "mca": {}})
        else:
            delta = _metric_delta(before["metrics"], after["metrics"])
            added = sorted(set(after["metrics"]["callees"]) - set(before["metrics"]["callees"]))
            removed = sorted(set(before["metrics"]["callees"]) - set(after["metrics"]["callees"]))
            flags = {callee: callee_flags(callee) for callee in added if callee_flags(callee)}
            nonzero = any(delta[key] for key in ("instructions", "stack_frame", "stack_slot_ops",
                                                 "calls", "instances"))
            nonzero |= any(delta["vectors"].values()) or any(delta["traps"].values())
            base_mca, head_mca = before.get("mca", {}), after.get("mca", {})
            mca_changed = _mca_changed(base_mca, head_mca)
            if nonzero or added or removed or mca_changed:
                rows.append({"symbol": name, "status": "changed", "delta": delta,
                             "added_callees": added, "removed_callees": removed, "flags": flags,
                             "base_mca": base_mca, "mca": head_mca})
    return rows


def _flatten_mca(rows: list[dict]) -> list[dict]:
    entries = []
    for row in rows:
        for side, field in (("base", "base_mca"), ("head", "mca")):
            for measured in (row.get(field) or {}).values():
                entries.append({"symbol": row["symbol"], "target": row.get("target"),
                                "side": side, **measured})
    return entries


def render_json(report: dict) -> str:
    return json.dumps(report, indent=2) + "\n"


def render_text(report: dict) -> str:
    lines = [f"asm_mca_diff crate={report['crate']} base={report.get('base') or 'single'} heads={len(report.get('targets', {}))}"]
    lines += [f"note: {note}" for note in report.get("notes", [])]
    for row in report.get("symbols", []):
        target = row.get("target") or "unknown"
        if row["status"] == "single":
            metrics = row["metrics"]
            vectors = ", ".join(f"{key}={value}" for key, value in metrics["vectors"].items() if value)
            lines.append(f"single: {row['symbol']} target={target} insns={metrics['instructions']} "
                         f"frame={metrics['stack_frame']} slots={metrics['stack_slot_ops']} "
                         f"calls={metrics['calls']}"
                         + (f" vectors=({vectors})" if vectors else ""))
            continue
        if row["status"] != "changed":
            lines.append(f"{row['status']}: {row['symbol']} target={target}")
            continue
        delta = row["delta"]
        vectors = ", ".join(f"{key}{value:+d}" for key, value in delta["vectors"].items() if value)
        traps = ", ".join(f"{key}{value:+d}" for key, value in delta["traps"].items() if value)
        lines.append(f"changed: {row['symbol']} target={target} insns{delta['instructions']:+d} "
                     f"frame{delta['stack_frame']:+d} slots{delta['stack_slot_ops']:+d} calls{delta['calls']:+d}")
        if vectors:
            lines.append(f"  vectors: {vectors}")
        if traps:
            lines.append(f"  traps: {traps}")
        if row["added_callees"]:
            lines.append("  added callees: " + ", ".join(row["added_callees"]))
            for callee, flags in row["flags"].items():
                lines.append(f"    {callee}: {', '.join(flags)}")
        if row["removed_callees"]:
            lines.append("  removed callees: " + ", ".join(row["removed_callees"]))
    mca = _flatten_mca(report.get("symbols", []))
    if mca:
        lines.append("llvm-mca:")
        for entry in mca:
            lines.append(f"  {entry['symbol']} target={entry.get('target') or 'unknown'} "
                         f"{entry['loop']} {entry['cpu']}: "
                         f"rthroughput={entry['block_rthroughput']} ipc={entry['ipc']} "
                         f"uops/iter={entry['uops_per_iteration']} cycles={entry['total_cycles']} "
                         f"side={entry['side']}")
    return "\n".join(lines) + "\n"


def render_md(report: dict) -> str:
    lines = ["## asm_mca_diff", "", f"Crate: `{report['crate']}`, base: `{report.get('base') or 'single'}`", ""]
    for note in report.get("notes", []):
        lines.append(f"- Note: {note}")
    if report.get("notes"):
        lines.append("")
    rows = report.get("symbols", [])
    single_mode = any(row["status"] == "single" for row in rows)
    if single_mode:
        lines += ["| Symbol | Status | insns | frame | slots | calls | Target | Vectors | Traps | "
                  "Added callees | Removed callees | Flags |",
                  "|---|---|---:|---:|---:|---:|---|---|---|---|---|---|"]
    else:
        lines += ["| Symbol | Status | Δ insns | Δ frame | Δ slots | Δ calls | Target | Vectors | Traps | "
                  "Added callees | Removed callees | Flags |",
                  "|---|---|---:|---:|---:|---:|---|---|---|---|---|---|"]
    for row in rows:
        target = row.get("target") or ""
        if row["status"] == "single":
            metrics = row["metrics"]
            lines.append(f"| `{row['symbol']}` | single | {metrics['instructions']} | "
                         f"{metrics['stack_frame']} | {metrics['stack_slot_ops']} | "
                         f"{metrics['calls']} | `{target}` | | | | | |")
        elif row["status"] == "changed":
            delta = row["delta"]
            vectors = ", ".join(f"{key}{value:+d}" for key, value in delta["vectors"].items() if value)
            traps = ", ".join(f"{key}{value:+d}" for key, value in delta["traps"].items() if value)
            added = ", ".join(f"`{callee}`" for callee in row["added_callees"])
            removed = ", ".join(f"`{callee}`" for callee in row["removed_callees"])
            flags = "; ".join(f"`{callee}`: {', '.join(values)}" for callee, values in row["flags"].items())
            lines.append(f"| `{row['symbol']}` | changed | {delta['instructions']:+d} | "
                         f"{delta['stack_frame']:+d} | {delta['stack_slot_ops']:+d} | "
                         f"{delta['calls']:+d} | `{target}` | {vectors} | {traps} | "
                         f"{added} | {removed} | {flags} |")
        else:
            lines.append(f"| `{row['symbol']}` | {row['status']} | | | | | `{target}` | | | | | |")
    mca = _flatten_mca(rows)
    if mca:
        lines += ["", "| Symbol / Loop | Target CPU | BlockRThroughput | IPC | uOps/iter | TotalCycles | Side | Target |",
                  "|---|---|---:|---:|---:|---:|---|---|"]
        for entry in mca:
            lines.append(f"| `{entry['symbol']}` ({entry['loop']}) | `{entry['cpu']}` | "
                         f"{entry['block_rthroughput']} | {entry['ipc']} | "
                         f"{entry['uops_per_iteration']} | {entry['total_cycles']} | "
                         f"{entry['side']} | `{entry.get('target') or ''}` |")
    return "\n".join(lines) + "\n"


def render_report(report: dict, fmt: str) -> str:
    return {"json": render_json, "md": render_md, "text": render_text}[fmt](report)


def _run(command: list[str], cwd: Path, env: dict | None = None, check: bool = True):
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=check, timeout=600)


def host_triple() -> str:
    try:
        output = _run(["rustc", "-vV"], Path.cwd(), check=False).stdout
        match = re.search(r"^host:\s*(\S+)", output, re.MULTILINE)
        if match:
            return match[1]
    except OSError:
        pass
    machine = platform.machine().lower()
    return {"amd64": "x86_64-unknown-linux-gnu", "arm64": "aarch64-apple-darwin"}.get(
        machine, f"{machine}-unknown-unknown")


def resolve_base(root: Path, base_ref: str | None) -> str:
    if base_ref:
        return _run(["git", "rev-parse", base_ref], root).stdout.strip()
    return _run(["git", "merge-base", "HEAD", "origin/main"], root).stdout.strip()


def emit_asm(root: Path, crate: str, triple: str, target_dir: Path) -> tuple[str | None, str]:
    env = dict(os.environ, CARGO_INCREMENTAL="0", CARGO_TARGET_DIR=str(target_dir))
    command = ["cargo", "rustc", "--locked", "--profile", "fast", "-p", crate, "--lib",
               "--target", triple, "--", "--emit=asm", "-C", "codegen-units=1"]
    try:
        result = _run(command, root, env=env, check=False)
    except subprocess.TimeoutExpired:
        return None, "cargo timed out"
    except OSError as error:
        return None, f"cannot run cargo: {error}"
    if result.returncode != 0:
        tail = (result.stderr.strip().splitlines() or ["cargo rustc failed"])[-1]
        return None, tail
    files = sorted(target_dir.rglob("*.s"))
    if not files:
        return None, "cargo wrote no .s file"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in files), ""


def build_report(crate: str, root: Path, base_sha: str | None, targets: list[str], cpus: list[str],
                 single: bool, iterations: int) -> dict:
    notes: list[str] = []
    demangler = Demangler(notes=notes)
    report = {"crate": crate, "base": None if single else base_sha, "targets": {}, "notes": notes,
              "symbols": []}
    worktree = None
    with tempfile.TemporaryDirectory(prefix="asm-mca-diff-") as temporary:
        work = Path(temporary)
        try:
            if not single:
                worktree = work / "base"
                _run(["git", "worktree", "add", "--detach", str(worktree), base_sha], root)
            heads: dict[str, dict] = {}
            bases: dict[str, dict] = {}
            for triple in targets:
                target_cpus = cpus_for_target(triple, cpus, notes)
                head_text, error = emit_asm(root, crate, triple, work / f"head-{triple}")
                if head_text is None:
                    notes.append(f"skipped head {triple}: {error}")
                else:
                    heads[triple] = analyze_assembly(head_text, demangler, target_cpus, iterations,
                                                     target=triple, notes=notes)
                if not single:
                    base_text, error = emit_asm(worktree, crate, triple, work / f"base-{triple}")
                    if base_text is None:
                        notes.append(f"skipped base {triple}: {error}")
                    else:
                        bases[triple] = analyze_assembly(base_text, demangler, target_cpus, iterations,
                                                         target=triple, notes=notes)
                if single:
                    if triple in heads:
                        report["targets"][triple] = {
                            "head_symbols": sorted(heads[triple]),
                            "base_symbols": [],
                        }
                        for name, entry in heads[triple].items():
                            report["symbols"].append({"symbol": name, "status": "single",
                                                      "target": triple, "metrics": entry["metrics"],
                                                      "mca": entry.get("mca", {})})
                elif triple in heads and triple in bases:
                    report["targets"][triple] = {
                        "head_symbols": sorted(heads[triple]),
                        "base_symbols": sorted(bases[triple]),
                    }
                    rows = diff_reports(bases[triple], heads[triple])
                    for row in rows:
                        row["target"] = triple
                    report["symbols"].extend(rows)
            if not report["targets"]:
                notes.append("no target produced assembly")
        finally:
            if worktree is not None:
                try:
                    _run(["git", "worktree", "remove", "--force", str(worktree)], root, check=False)
                except OSError:
                    pass
    notes[:] = list(dict.fromkeys(notes))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("crate", help="workspace crate to inspect, e.g. horizon-simd")
    parser.add_argument("--base", help="git ref to compare against (default: merge-base with origin/main)")
    parser.add_argument("--single", action="store_true", help="analyze only the current tree")
    parser.add_argument("--format", choices=("text", "md", "json"), default="text")
    parser.add_argument("--target", action="append", dest="targets",
                        help="target triple (repeatable; default: host and aarch64-unknown-linux-gnu)")
    parser.add_argument("--cpu", action="append", dest="cpus", help="llvm-mca CPU (repeatable)")
    parser.add_argument("--mca-iterations", type=int, default=100)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    root = args.root.resolve()
    targets = args.targets or [host_triple()]
    if not args.targets and targets[0].startswith("x86_64") and "aarch64-unknown-linux-gnu" not in targets:
        targets.append("aarch64-unknown-linux-gnu")
    cpus = args.cpus or list(ALL_CPUS)
    try:
        base_sha = None if args.single else resolve_base(root, args.base)
    except (OSError, subprocess.CalledProcessError) as error:
        base_sha = None
        if not args.single:
            print(f"asm_mca_diff: cannot resolve base ref ({error})", file=sys.stderr)
            return 2
    report = build_report(args.crate, root, base_sha, targets, cpus, args.single, args.mca_iterations)
    sys.stdout.write(render_report(report, args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
