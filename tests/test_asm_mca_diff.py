"""Offline tests for tools/asm_mca_diff.py with synthetic assembly fixtures."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest import mock

TOOL = Path(__file__).resolve().parents[1] / "tools/asm_mca_diff.py"
SPEC = importlib.util.spec_from_file_location("asm_mca_diff", TOOL)
mca = importlib.util.module_from_spec(SPEC)
sys.modules["asm_mca_diff"] = mca
SPEC.loader.exec_module(mca)

X86_ASM = """\
    .text
    .globl _ZN3foo3bar17h0123456789abcdefE
    .type _ZN3foo3bar17h0123456789abcdefE,@function
_ZN3foo3bar17h0123456789abcdefE:
    .cfi_startproc
    pushq %rbp
    subq $32, %rsp
    movq (%rdi), %rax
    addq (%rsp), %rax
    vmovd %eax, %xmm0
    callq _ZN5alloc3vec12do_reserve17h1111111111111111E
    callq panic_bounds_check
    vmovdqu (%rdi), %ymm0
    vzeroupper
.LBB17_3:
    vmovdqu %ymm0, %ymm1
    vpaddd %ymm1, %ymm0, %ymm2
    vfmadd213ps %ymm2, %ymm0, %ymm1
    jne .LBB17_3
    addq $32, %rsp
    popq %rbp
    retq
    .cfi_endproc
    .size _ZN3foo3bar17h0123456789abcdefE, .-_ZN3foo3bar17h0123456789abcdefE
"""

NESTED_ASM = """\
    .globl nested
nested:
.Louter:
    movq %rax, %rbx
    addq $1, %rbx
.Lshort:
    nop
    je .Lshort
.Linner:
    movq %rax, %rcx
    addq $1, %rcx
    subq %rdx, %rcx
    jne .Linner
    cmp %rax, %rax
    jne .Louter
    retq
"""

ARM_ASM = """\
    .globl arm_fn
arm_fn:
    stp x29, x30, [sp, #-16]!
    ldr q0, [x0]
    add v1.4s, v0.4s, v2.4s
    bl horizon_simd::helper
    ldp x29, x30, [sp], #16
    ret
"""

TRAP_ASM = """\
    .globl traps
traps:
    vmaskmovps %ymm0, %ymm1, (%rdi)
    vgatherdps %ymm0, (%rdi), %ymm1
    popcnt %rax, %rbx
    lzcnt %rcx, %rdx
"""

MISSING_ASM = """\
    .globl present
present:
    retq
"""


class FakeDemangler:
    def __init__(self, mapping):
        self.mapping = mapping

    def map(self, names):
        return {name: self.mapping.get(name, name) for name in names}


class ParseTests(unittest.TestCase):
    def test_parse_finds_top_level_symbols_and_ignores_directives_and_comments(self):
        symbols = mca.parse_asm(X86_ASM)
        self.assertEqual(list(symbols), ["_ZN3foo3bar17h0123456789abcdefE"])
        symbol = symbols["_ZN3foo3bar17h0123456789abcdefE"]
        self.assertEqual(len(symbol.instructions), 16)
        self.assertEqual(symbol.instructions[0].mnemonic, "pushq")
        self.assertNotIn("cfi_startproc", [i.mnemonic for i in symbol.instructions])
        self.assertTrue(any(kind == "label" and value == ".LBB17_3" for kind, value in symbol.items))

    def test_canonical_name_strips_rust_v0_hash_and_uses_demangled_name(self):
        self.assertEqual(mca.canonical_name("_RNvCs123_3foo3bar"), "_RNvCs123_3foo3bar")
        self.assertEqual(mca.canonical_name("a::b::c::h0123456789abcdef"), "a::b::c")
        self.assertEqual(mca.canonical_name("_Z...", "demo::func::h0123456789abcdef"), "demo::func")

    def test_missing_demangler_keeps_raw_names(self):
        demangler = mca.Demangler(tool="/no/such/llvm-cxxfilt")
        self.assertEqual(demangler.map(["_ZN3foo3barE"]), {"_ZN3foo3barE": "_ZN3foo3barE"})

    def test_failed_demangler_is_noted(self):
        notes = []
        demangler = mca.Demangler(tool="/no/such/llvm-cxxfilt", notes=notes)
        self.assertEqual(demangler.map(["_ZN3foo3barE"]), {"_ZN3foo3barE": "_ZN3foo3barE"})
        self.assertTrue(any("llvm-cxxfilt" in note for note in notes))

    def test_macho_labels_stay_local_but_elf_labels_starting_with_l_stay_symbols(self):
        macho = "_ZN3foo3barE:\n    nop\nLBB0_1:\n    retq\nlbb_2:\n    retq\n"
        symbols = mca.parse_asm(macho, "aarch64-apple-darwin")
        self.assertEqual(list(symbols), ["_ZN3foo3barE"])
        labels = [value for kind, value in symbols["_ZN3foo3barE"].items if kind == "label"]
        self.assertEqual(labels, ["LBB0_1", "lbb_2"])
        elf = mca.parse_asm("LocalSym:\n    retq\n")
        self.assertEqual(list(elf), ["LocalSym"])

    def test_callee_names_strip_got_relocations_and_reject_memory_operands(self):
        self.assertEqual(mca._callee_name("*foo@GOTPCREL(%rip)"), "foo")
        self.assertEqual(mca._callee_name("horizon_simd::helper@PLT"), "horizon_simd::helper")
        self.assertIsNone(mca._callee_name("*8(%rax)"))
        self.assertIsNone(mca._callee_name("*%rax"))


class LoopTests(unittest.TestCase):
    def test_extracts_only_innermost_loops_of_at_least_four_instructions(self):
        symbols = mca.parse_asm(NESTED_ASM)
        loops = mca.extract_loops(symbols["nested"].items)
        self.assertEqual([loop.label for loop in loops], [".Linner"])
        self.assertEqual(len(loops[0].instructions), 4)
        self.assertEqual(loops[0].instructions[-1].mnemonic, "jne")

    def test_outer_loop_with_only_short_inner_loop_is_not_reported(self):
        asm = "f:\n.Louter:\n    nop\n.Lshort:\n    nop\n    jne .Lshort\n    jne .Louter\n"
        symbols = mca.parse_asm(asm)
        self.assertEqual(mca.extract_loops(symbols["f"].items), [])

    def test_multiple_back_edges_to_one_header_keep_the_largest_body(self):
        asm = ("f:\n.Lloop:\n    nop\n    nop\n    nop\n    je .Lloop\n"
               "    nop\n    jne .Lloop\n")
        symbols = mca.parse_asm(asm)
        loops = mca.extract_loops(symbols["f"].items)
        self.assertEqual(len(loops), 1)
        self.assertEqual(len(loops[0].instructions), 6)
        self.assertEqual(loops[0].instructions[-1].mnemonic, "jne")


class MetricsTests(unittest.TestCase):
    def test_structural_metrics_count_vectors_frame_slots_calls_and_traps(self):
        symbols = mca.parse_asm(X86_ASM)
        symbol = symbols["_ZN3foo3bar17h0123456789abcdefE"]
        loops = mca.extract_loops(symbol.items)
        metrics = mca.structural_metrics(symbol.instructions, loops)
        self.assertEqual(metrics["instructions"], 16)
        self.assertEqual(metrics["vectors"], {"zmm": 0, "ymm": 4, "xmm": 1, "neon": 0})
        self.assertEqual(metrics["stack_frame"], 32)
        self.assertEqual(metrics["stack_slot_ops"], 1)
        self.assertEqual(metrics["calls"], 2)
        self.assertEqual(metrics["callees"], ["_ZN5alloc3vec12do_reserve17h1111111111111111E",
                                              "panic_bounds_check"])
        self.assertEqual(metrics["traps"], {"vzeroupper": 1, "vzeroupper_in_loop": 0, "vmaskmov": 0,
                                            "vgather": 0, "fma": 1, "popcnt_lzcnt": 0})

    def test_trap_mnemonics_and_arm_neon_and_frame_counts(self):
        traps = mca.structural_metrics(mca.parse_asm(TRAP_ASM)["traps"].instructions)
        self.assertEqual(traps["traps"]["vmaskmov"], 1)
        self.assertEqual(traps["traps"]["vgather"], 1)
        self.assertEqual(traps["traps"]["popcnt_lzcnt"], 2)
        self.assertEqual(traps["vectors"], {"zmm": 0, "ymm": 2, "xmm": 0, "neon": 0})
        arm = mca.parse_asm(ARM_ASM)["arm_fn"]
        metrics = mca.structural_metrics(arm.instructions)
        self.assertEqual(metrics["vectors"]["neon"], 2)
        self.assertEqual(metrics["stack_frame"], 16)
        self.assertEqual(metrics["stack_slot_ops"], 0)
        self.assertEqual(metrics["callees"], ["horizon_simd::helper"])

    def test_in_loop_vzeroupper_is_reported_separately(self):
        symbols = mca.parse_asm(X86_ASM.replace("    vzeroupper\n.LBB17_3:", ".LBB17_3:\n    vzeroupper"))
        symbol = symbols["_ZN3foo3bar17h0123456789abcdefE"]
        loops = mca.extract_loops(symbol.items)
        metrics = mca.structural_metrics(symbol.instructions, loops)
        self.assertEqual(metrics["traps"]["vzeroupper"], 1)
        self.assertEqual(metrics["traps"]["vzeroupper_in_loop"], 1)

    def test_vzeroupper_in_short_or_outer_loop_is_counted_once(self):
        asm = ("f:\n.Louter:\n    vzeroupper\n.Lshort:\n    nop\n    jne .Lshort\n"
               "    nop\n    jne .Louter\n    retq\n")
        metrics = mca.analyze_assembly(asm)["f"]["metrics"]
        self.assertEqual(metrics["traps"]["vzeroupper_in_loop"], 1)

    def test_integer_gather_masked_move_and_neon_fma_count_as_traps(self):
        asm = ("t:\n    vpgatherdd %xmm0, (%rdi), %xmm1\n"
               "    vpmaskmovd %xmm0, %xmm1, (%rdi)\n"
               "    fmla v0.4s, v1.4s, v2.4s\n    fmls v0.4s, v1.4s, v2.4s\n")
        metrics = mca.structural_metrics(mca.parse_asm(asm)["t"].instructions)
        self.assertEqual(metrics["traps"]["vgather"], 1)
        self.assertEqual(metrics["traps"]["vmaskmov"], 1)
        self.assertEqual(metrics["traps"]["fma"], 2)

    def test_stack_frame_ignores_spills_and_counts_shifts_negative_add_and_probe_loop(self):
        spill = "f:\n    subss 12(%rsp), %xmm0\n    subl $1, 12(%rsp)\n    retq\n"
        self.assertEqual(mca.structural_metrics(mca.parse_asm(spill)["f"].instructions)["stack_frame"], 0)
        arm = ("arm:\n    stp x29, x30, [sp, #-32]!\n    sub sp, sp, #1, lsl #12\n"
               "    sub sp, sp, #912\n    ret\n")
        self.assertEqual(mca.structural_metrics(mca.parse_asm(arm)["arm"].instructions)["stack_frame"], 5040)
        negative = "neg:\n    addq $-128, %rsp\n    retq\n"
        self.assertEqual(mca.structural_metrics(mca.parse_asm(negative)["neg"].instructions)["stack_frame"], 128)
        probe = ("probe:\n    subq $36864, %r11\n.Lprobe:\n    subq $4096, %rsp\n"
                 "    testq %rsp, (%r11)\n    nop\n    jne .Lprobe\n    subq $3144, %rsp\n    retq\n")
        symbol = mca.parse_asm(probe)["probe"]
        loops = mca.extract_loops(symbol.items)
        metrics = mca.structural_metrics(symbol.instructions, loops)
        self.assertEqual(metrics["stack_frame"], 40008)

    def test_external_tail_jumps_are_callees_but_local_jumps_are_not(self):
        asm = "tail:\n.Llocal:\n    nop\n    jmp external_a\n    b external_b\n    jmp .Llocal\n"
        symbol = mca.parse_asm(asm)["tail"]
        labels = {value for kind, value in symbol.items if kind == "label"}
        metrics = mca.structural_metrics(symbol.instructions, labels=labels)
        self.assertEqual(metrics["callees"], ["external_a", "external_b"])

    def test_tail_only_callee_is_canonical_and_flagged(self):
        raw = "_RNvCs5Y3ucM4lYcy_12horizon_simd6helper"
        name = "horizon_simd::helper"
        demangler = FakeDemangler({raw: name, ".Llocal": "not a callee", "LBB0_1": "not a callee"})
        for triple, call, tail, local, nop in (
            ("x86_64-unknown-linux-gnu", f"callq *{raw}@GOTPCREL(%rip)", f"jmpq *{raw}@GOTPCREL(%rip)",
             "jmp .Llocal", "nop"),
            ("aarch64-apple-darwin", f"bl {raw}", f"b {raw}", "b LBB0_1", "nop"),
        ):
            with self.subTest(triple=triple):
                label = local.split()[1]
                before = mca.analyze_assembly(f"bench:\n  {nop}\n", demangler, target=triple)
                ordinary = mca.analyze_assembly(f"bench:\n  {call}\n", demangler, target=triple)
                tail_only = mca.analyze_assembly(
                    f"bench:\n  {local}\n{label}:\n  {tail}\n", demangler, target=triple)
                self.assertEqual(tail_only["bench"]["metrics"]["callees"], [name])
                self.assertEqual(tail_only["bench"]["metrics"]["calls"], 0)
                self.assertEqual(ordinary["bench"]["metrics"]["calls"], 1)
                [added] = mca.diff_reports(before, tail_only)
                self.assertEqual(added["added_callees"], [name])
                self.assertEqual(added["flags"], {name: ["uninlined_horizon_simd"]})
                [changed] = mca.diff_reports(ordinary, tail_only)
                self.assertEqual((changed["added_callees"], changed["removed_callees"], changed["flags"]),
                                 ([], [], {}))
                self.assertEqual(changed["delta"]["calls"], -1)

    def test_uninlined_horizon_simd_flag_matches_trait_impls_but_not_raw_names(self):
        self.assertEqual(mca.callee_flags("horizon_simd::helper"), ["uninlined_horizon_simd"])
        self.assertEqual(mca.callee_flags("<horizon_simd::Vec as core::ops::arith::Add>::add"),
                         ["uninlined_horizon_simd"])
        self.assertEqual(mca.callee_flags("_ZN12horizon_simd6helper17h0123456789abcdefE"), [])


class McaTests(unittest.TestCase):
    def test_parses_llvm_mca_summary_json(self):
        payload = json.dumps({"CodeRegions": [{"SummaryView": {
            "BlockRThroughput": 7.5, "IPC": 0.5, "uOps Per Cycle": 1.0, "TotalCycles": 1601}}]})
        got = mca.parse_mca_json(payload, 10, 100)
        self.assertEqual(got["block_rthroughput"], 7.5)
        self.assertEqual(got["ipc"], 0.5)
        self.assertEqual(got["uops_per_iteration"], 20.0)
        self.assertEqual(got["total_cycles"], 1601.0)
        self.assertEqual(got["instructions"], 10)

    def test_bad_or_missing_summary_is_skipped(self):
        self.assertIsNone(mca.parse_mca_json("not json", 10, 100))
        self.assertIsNone(mca.parse_mca_json('{"CodeRegion": {}}', 10, 100))
        self.assertIsNone(mca.parse_mca_json('{"CodeRegions": []}', 10, 100))
        self.assertIsNone(mca.parse_mca_json('{"CodeRegions": [{}]}', 10, 100))
        self.assertIsNone(mca.run_mca([], "skylake", exe="/no/such/llvm-mca"))

    def test_run_mca_passes_triple_and_reports_missing_or_failed_tool(self):
        payload = json.dumps({"CodeRegions": [{"SummaryView": {
            "BlockRThroughput": 1.0, "IPC": 1.0, "uOps Per Cycle": 1.0, "TotalCycles": 10}}]})
        fake = types.SimpleNamespace(returncode=0, stdout=payload, stderr="")
        notes = []
        with mock.patch.object(mca.subprocess, "run", return_value=fake) as run:
            got = mca.run_mca([], "skylake", exe="/usr/bin/llvm-mca",
                              triple="aarch64-unknown-linux-gnu", notes=notes)
        self.assertEqual(got["block_rthroughput"], 1.0)
        self.assertIn("-mtriple=aarch64-unknown-linux-gnu", run.call_args[0][0])
        self.assertIn("-mcpu=skylake", run.call_args[0][0])
        notes = []
        self.assertIsNone(mca.run_mca([], "skylake", exe="/no/such/llvm-mca", notes=notes))
        self.assertTrue(any("llvm-mca" in note for note in notes))
        notes = []
        failed = types.SimpleNamespace(returncode=1, stdout="", stderr="bad cpu\n")
        with mock.patch.object(mca.subprocess, "run", return_value=failed):
            self.assertIsNone(mca.run_mca([], "bad", exe="/usr/bin/llvm-mca", notes=notes))
        self.assertTrue(any("bad cpu" in note for note in notes))
        notes = []
        with mock.patch.object(mca.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("llvm-mca", 60)):
            self.assertIsNone(mca.run_mca([], "bad", exe="/usr/bin/llvm-mca", notes=notes))
        self.assertTrue(any("timed out" in note for note in notes))

    def test_analyze_passes_target_to_llvm_mca(self):
        calls = []

        def fake_run_mca(instructions, cpu, iterations=100, exe=None, triple=None, notes=None):
            calls.append(triple)
            return None

        with mock.patch.object(mca, "run_mca", side_effect=fake_run_mca):
            mca.analyze_assembly(MISSING_ASM, cpus=["skylake"], target="aarch64-unknown-linux-gnu")
        self.assertEqual(calls, ["aarch64-unknown-linux-gnu"])

    def test_cpus_are_filtered_by_target(self):
        self.assertEqual(mca.cpus_for_target("x86_64-unknown-linux-gnu"), ["skylake", "znver4"])
        self.assertEqual(mca.cpus_for_target("aarch64-unknown-linux-gnu"),
                         ["cortex-a55", "apple-m1", "neoverse-v1"])
        self.assertEqual(mca.cpus_for_target("aarch64-unknown-linux-gnu", ["skylake"]), [])
        self.assertEqual(mca.cpus_for_target("riscv64gc-unknown-linux-gnu", ["skylake"]), ["skylake"])

    def test_unknown_cpu_is_kept_and_other_architecture_cpu_is_noted(self):
        notes = []
        cpus = mca.cpus_for_target("x86_64-unknown-linux-gnu", ["icelake-server", "apple-m1"], notes)
        self.assertEqual(cpus, ["icelake-server"])
        self.assertEqual(len(notes), 1)
        self.assertIn("apple-m1", notes[0])


class DiffTests(unittest.TestCase):
    def test_diff_reports_added_removed_changed_and_flags_new_callees(self):
        base_asm = MISSING_ASM + """\
    .globl keep
keep:
    callq old_helper
    retq
    .globl gone
gone:
    retq
"""
        head_asm = base_asm.replace("    .globl gone\ngone:\n    retq\n", "") + """\
    .globl added
added:
    retq
"""
        head_asm = head_asm.replace("callq old_helper",
                                    "callq _ZN5alloc3vec12do_reserveE\n    callq panic_bounds_check\n"
                                    "    callq horizon_simd::helper")
        demangler = FakeDemangler({"_ZN5alloc3vec12do_reserveE": "alloc::vec::do_reserve"})
        base = mca.analyze_assembly(base_asm, demangler)
        head = mca.analyze_assembly(head_asm, demangler)
        rows = {row["symbol"]: row for row in mca.diff_reports(base, head)}
        self.assertEqual(rows["added"]["status"], "added")
        self.assertEqual(rows["gone"]["status"], "removed")
        changed = rows["keep"]
        self.assertEqual(changed["status"], "changed")
        self.assertEqual(changed["delta"]["calls"], 2)
        self.assertEqual(changed["added_callees"], ["alloc::vec::do_reserve", "horizon_simd::helper",
                                                    "panic_bounds_check"])
        self.assertEqual(changed["removed_callees"], ["old_helper"])
        self.assertEqual(changed["flags"]["alloc::vec::do_reserve"], ["alloc"])
        self.assertEqual(changed["flags"]["horizon_simd::helper"], ["uninlined_horizon_simd"])
        self.assertEqual(changed["flags"]["panic_bounds_check"], ["panic"])

    def test_identical_reports_have_no_rows(self):
        base = mca.analyze_assembly(X86_ASM)
        self.assertEqual(mca.diff_reports(base, base), [])

    def test_duplicate_canonical_symbols_merge_metrics_and_instances(self):
        asm = "_ZN3a1E:\n    nop\n    retq\n_ZN3b1E:\n    nop\n    nop\n    retq\n"
        demangler = FakeDemangler({"_ZN3a1E": "demo::dup", "_ZN3b1E": "demo::dup"})
        reports = mca.analyze_assembly(asm, demangler)
        self.assertEqual(list(reports), ["demo::dup"])
        self.assertEqual(reports["demo::dup"]["metrics"]["instances"], 2)
        self.assertEqual(reports["demo::dup"]["metrics"]["instructions"], 5)

    def test_diff_keeps_both_mca_sides_and_ignores_one_sided_or_relabelled_samples(self):
        base = mca.analyze_assembly("foo:\n    retq\n")
        head = mca.analyze_assembly("foo:\n    retq\n")
        sample = {"loop": "loop .LBB1_1", "cpu": "skylake", "block_rthroughput": 1.0,
                  "ipc": 1.0, "uops_per_iteration": 1.0, "total_cycles": 10.0,
                  "instructions": 1, "iterations": 100}
        base["foo"]["mca"] = {"loop .LBB1_1@skylake": sample}
        self.assertEqual(mca.diff_reports(base, head), [])
        relabelled = dict(sample, loop="loop .LBB1_2")
        head["foo"]["mca"] = {"loop .LBB1_2@skylake": relabelled}
        self.assertEqual(mca.diff_reports(base, head), [])
        head["foo"]["mca"]["loop .LBB1_2@skylake"] = dict(relabelled, block_rthroughput=2.0)
        rows = mca.diff_reports(base, head)
        self.assertEqual(len(rows), 1)
        self.assertIn("base_mca", rows[0])
        self.assertIn("mca", rows[0])
        added = mca.diff_reports({}, head)[0]
        self.assertEqual(added["status"], "added")
        self.assertIn("mca", added)


class RenderTests(unittest.TestCase):
    REPORT = {
        "crate": "demo",
        "base": "abc123",
        "targets": {"x86_64-unknown-linux-gnu": {}},
        "notes": ["skipped head aarch64: linker missing"],
        "symbols": [{
            "symbol": "demo::func",
            "status": "changed",
            "target": "x86_64-unknown-linux-gnu",
            "delta": {"instructions": 2, "stack_frame": 0, "stack_slot_ops": 1, "calls": 1,
                      "vectors": {"zmm": 0, "ymm": 1, "xmm": 0, "neon": 0},
                      "traps": {"vzeroupper": 0, "vzeroupper_in_loop": 0, "vmaskmov": 0, "vgather": 0,
                                "fma": 0, "popcnt_lzcnt": 0}},
            "added_callees": ["demo::panic"],
            "removed_callees": [],
            "flags": {"demo::panic": ["panic"]},
            "mca": {"loop .L1@skylake": {"loop": "loop .L1", "cpu": "skylake",
                                         "block_rthroughput": 8.0, "ipc": 2.33,
                                         "uops_per_iteration": 23.0, "total_cycles": 816.0,
                                         "instructions": 10, "iterations": 100}},
        }],
    }

    def test_json_is_machine_readable_and_contains_deltas(self):
        data = json.loads(mca.render_json(self.REPORT))
        self.assertEqual(data["symbols"][0]["delta"]["instructions"], 2)
        self.assertEqual(data["symbols"][0]["mca"]["loop .L1@skylake"]["cpu"], "skylake")

    def test_text_and_markdown_include_notes_symbols_callees_and_mca_table(self):
        text = mca.render_text(self.REPORT)
        self.assertIn("note: skipped head", text)
        self.assertIn("changed: demo::func", text)
        self.assertIn("target=x86_64-unknown-linux-gnu", text)
        self.assertIn("demo::panic: panic", text)
        self.assertIn("rthroughput=8.0", text)
        markdown = mca.render_md(self.REPORT)
        self.assertIn("| `demo::func` | changed | +2 |", markdown)
        self.assertIn("| `demo::func` (loop .L1) | `skylake` | 8.0 | 2.33 |", markdown)
        self.assertIn("Note: skipped head", markdown)
        self.assertIn("`demo::panic`", markdown)
        self.assertIn("`demo::panic`: panic", markdown)

    def test_markdown_includes_vectors_traps_removed_callees_flags_and_both_mca_sides(self):
        report = json.loads(json.dumps(self.REPORT))
        row = report["symbols"][0]
        row["delta"]["traps"]["fma"] = 1
        row["removed_callees"] = ["old::helper"]
        row["base_mca"] = {"loop .L1@skylake": {
            "loop": "loop .L1", "cpu": "skylake", "block_rthroughput": 9.0, "ipc": 2.0,
            "uops_per_iteration": 25.0, "total_cycles": 900.0, "instructions": 10, "iterations": 100}}
        markdown = mca.render_md(report)
        self.assertIn("ymm+1", markdown)
        self.assertIn("fma+1", markdown)
        self.assertIn("`old::helper`", markdown)
        self.assertIn("`demo::panic`: panic", markdown)
        self.assertIn("| 9.0 | 2.0 | 25.0 | 900.0 | base |", markdown)
        self.assertIn("| 8.0 | 2.33 | 23.0 | 816.0 | head |", markdown)
        text = mca.render_text(report)
        self.assertIn("side=base", text)
        self.assertIn("side=head", text)
        self.assertIn("target=x86_64-unknown-linux-gnu", text)

    def test_single_markdown_prints_values_and_target(self):
        report = {"crate": "demo", "base": None, "targets": {}, "notes": [], "symbols": [{
            "symbol": "demo::func", "status": "single", "target": "aarch64-apple-darwin",
            "metrics": {"instructions": 7, "stack_frame": 16, "stack_slot_ops": 0, "calls": 1,
                        "vectors": {"zmm": 0, "ymm": 0, "xmm": 0, "neon": 2}, "instances": 1},
            "mca": {}}]}
        markdown = mca.render_md(report)
        self.assertIn("| Symbol | Status | insns | frame | slots | calls |", markdown)
        self.assertIn("| `demo::func` | single | 7 | 16 | 0 | 1 | `aarch64-apple-darwin` |", markdown)
        self.assertIn("target=aarch64-apple-darwin", mca.render_text(report))


class WorkflowTests(unittest.TestCase):
    def test_emit_asm_returns_timeout_note(self):
        with mock.patch.object(mca, "_run", side_effect=subprocess.TimeoutExpired("cargo", 600)):
            text, note = mca.emit_asm(Path("."), "demo", "x86_64-unknown-linux-gnu", Path("/tmp/target"))
        self.assertIsNone(text)
        self.assertIn("timed out", note)

    def test_single_rows_have_target_and_comparison_skips_failed_side(self):
        with mock.patch.object(mca, "emit_asm", return_value=(MISSING_ASM, "")):
            report = mca.build_report("demo", Path("."), None, ["x86_64-unknown-linux-gnu"], [], True, 100)
        self.assertEqual(report["symbols"][0]["target"], "x86_64-unknown-linux-gnu")
        self.assertEqual(report["symbols"][0]["status"], "single")

        def fake_emit(root, crate, triple, target_dir):
            if "base" in str(target_dir):
                return None, "build failed"
            return MISSING_ASM, ""

        ok = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with mock.patch.object(mca, "emit_asm", side_effect=fake_emit), \
             mock.patch.object(mca, "_run", return_value=ok):
            report = mca.build_report("demo", Path("."), "abc", ["x86_64-unknown-linux-gnu"], [], False, 100)
        self.assertEqual(report["symbols"], [])
        self.assertEqual(report["targets"], {})
        self.assertTrue(any("skipped base" in note for note in report["notes"]))

    def test_unresolved_base_exits_nonzero_in_text_and_json(self):
        for fmt in ("text", "json"):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(mca, "resolve_base",
                                   side_effect=subprocess.CalledProcessError(128, ["git"])), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = mca.main(["demo", "--base", "missing", "--format", fmt])
            self.assertNotEqual(code, 0)
            self.assertEqual(out.getvalue(), "")
        out = io.StringIO()
        done = {"crate": "demo", "base": "abc", "targets": {}, "notes": [], "symbols": []}
        with mock.patch.object(mca, "resolve_base", return_value="abc"), \
             mock.patch.object(mca, "build_report", return_value=done), \
             contextlib.redirect_stdout(out):
            code = mca.main(["demo", "--base", "main"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
