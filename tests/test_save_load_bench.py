import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import save_load_bench as bench
from tools.save_load_bench import (
    EXIT_HASH_MISMATCH,
    EXIT_INCONCLUSIVE,
    do_compare,
    metric_verdict,
    output_hash,
    primary_key,
    resolve_provenance,
)
from tests.environment import patched_environment


class PrimaryKeyTests(unittest.TestCase):
    def test_equal_depth_and_length_tie_breaks_deterministically(self):
        # load/save ties must not depend on set iteration (hash randomised
        # per process): the lexicographically first key always wins.
        keys = ["save.ns_per_chunk", "load.ns_per_chunk"]
        self.assertEqual(primary_key(keys), "load.ns_per_chunk")
        self.assertEqual(primary_key(list(reversed(keys))), "load.ns_per_chunk")
        self.assertEqual(primary_key(set(keys)), "load.ns_per_chunk")

    def test_shallowest_key_wins_and_no_match_is_none(self):
        self.assertEqual(primary_key(["a.b.ns_per_chunk", "ns_per_chunk"]), "ns_per_chunk")
        self.assertIsNone(primary_key(["chunks", "notes"]))


class MetricVerdictTests(unittest.TestCase):
    def test_win_needs_every_pair_beyond_the_spread(self):
        wins, _spread, deltas = metric_verdict([100] * 4, [80] * 4, 4)
        self.assertTrue(wins)
        self.assertEqual(deltas, [20] * 4)

    def test_one_slow_pair_loses_the_win(self):
        wins, _spread, _deltas = metric_verdict([100] * 4, [80, 80, 120, 80], 4)
        self.assertFalse(wins)

    def test_delta_inside_the_spread_is_not_a_win(self):
        wins, spread, _deltas = metric_verdict([100, 120, 80, 100], [90, 110, 70, 90], 4)
        self.assertGreater(spread, 10)
        self.assertFalse(wins)

    def test_too_few_or_mismatched_pairs_never_win(self):
        self.assertFalse(metric_verdict([100] * 3, [80] * 3, 4)[0])
        self.assertFalse(metric_verdict([100] * 4, [80] * 5, 4)[0])


class OutputHashTests(unittest.TestCase):
    def test_printed_output_hash_wins_and_input_digests_are_ignored(self):
        digest, how = output_hash({"input_sha256": "in", "sha256": "bare", "output_hash": "out"})
        self.assertEqual((digest, how), ("out", "printed:output_hash"))

    def test_two_different_digests_in_the_best_tier_are_ambiguous(self):
        digest, how = output_hash({"a": {"output_hash": "aaa"}, "b": {"output_hash": "bbb"}})
        self.assertIsNone(digest)
        self.assertTrue(how.startswith("ambiguous:"))

    def test_fallback_hash_ignores_timing_keys_only(self):
        first, _how = output_hash({"chunks": 10, "ns_per_chunk": 100})
        same, _how = output_hash({"chunks": 10, "ns_per_chunk": 999})
        different, _how = output_hash({"chunks": 11, "ns_per_chunk": 100})
        self.assertEqual(first, same)
        self.assertNotEqual(first, different)


class ResolveProvenanceTests(unittest.TestCase):
    PARSED = {"base": "base-bin", "branch": "branch-bin"}
    PROV = {
        "branch_head": "old-head",
        "branch_dirty": False,
        "base_sha": "old-base",
        "binary_sha256": PARSED,
    }

    def test_skip_build_keeps_the_verified_builds_base(self):
        got = resolve_provenance(True, None, self.PROV, self.PARSED, "new-head", True, "new-base")
        self.assertEqual(got, ("old-head", False, "build-provenance", "old-base"))

    def test_skip_build_without_verified_provenance_never_claims_todays_base(self):
        got = resolve_provenance(True, None, None, self.PARSED, "new-head", True, "new-base")
        self.assertEqual(got, ("unknown", None, "unknown", None))
        mismatched = dict(self.PROV, binary_sha256={"base": "x", "branch": "y"})
        got = resolve_provenance(True, mismatched, None, self.PARSED, "new-head", True, "new-base")
        self.assertEqual(got, ("unknown", None, "unknown", None))

    def test_fresh_build_records_the_current_checkout(self):
        got = resolve_provenance(False, None, None, self.PARSED, "new-head", True, "new-base")
        self.assertEqual(got, ("new-head", True, "built-this-invocation", "new-base"))


class DefaultResourcesTests(unittest.TestCase):
    def test_env_override_wins_when_it_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            with patched_environment({"HORIZON_TEST_RESOURCES": folder}):
                self.assertEqual(bench.default_resources_src(), folder)

    def test_no_hardcoded_maintainer_home(self):
        # Path.home() still needs the user profile on Windows.
        with patched_environment() as environment:
            environment.pop("HORIZON_TEST_RESOURCES", None)
            result = bench.default_resources_src()
        if str(Path.home()) != "/home/bob":
            self.assertNotIn("/home/bob/", result)


class DoCompareTests(unittest.TestCase):
    def build(self, root, pairs, *, branch_values=None, hashes=None, exit_code="0", manifest=None, skip=()):
        root = Path(root)
        (root / "results").mkdir(parents=True)
        (root / "manifest.json").write_text(json.dumps(manifest or {}))
        if exit_code is not None:
            (root / "exit-code.txt").write_text(exit_code + "\n")
        branch_values = branch_values or {}
        hashes = hashes or {}
        for pair in pairs:
            for arm, value in (("base", 100), ("branch", branch_values.get(pair, 80))):
                if (pair, arm) in skip:
                    continue
                data = {"load": {"ns_per_chunk": value}, "output_hash": hashes.get(arm, "aaa")}
                (root / "results" / f"pair{pair}-{arm}.json").write_text(json.dumps(data))
        return root

    def compare(self, root):
        with contextlib.redirect_stdout(io.StringIO()):
            return do_compare(root)

    def test_clean_win(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4))
            verdict, code, summary = self.compare(root)
            self.assertEqual((verdict, code), ("WIN", 0))
            self.assertEqual(summary["primary_metric"], "load.ns_per_chunk")
            self.assertTrue((root / "compare.json").is_file())

    def test_declared_pairs_must_all_be_acquired(self):
        for acquired_count in (4, 5, 6):
            with self.subTest(acquired_count=acquired_count), tempfile.TemporaryDirectory() as folder:
                root = self.build(Path(folder) / "r", range(acquired_count),
                                  manifest={"pairs": 5})
                verdict, code, summary = self.compare(root)
                self.assertEqual(summary["pairs"], list(range(acquired_count)))
                if acquired_count == 5:
                    self.assertEqual((verdict, code), ("WIN", 0))
                else:
                    self.assertEqual((verdict, code), ("INCONCLUSIVE", EXIT_INCONCLUSIVE))
                    self.assertNotIn("metrics", summary)

    def test_declared_pairs_do_not_count_stale_unacquired_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(5), branch_values={4: 120})
            acquired = ["exit-code.txt"] + [
                f"results/pair{pair}-{arm}.json"
                for pair in range(4) for arm in ("base", "branch")
            ]
            bench.write_manifest(root, {"pairs": 5, "acquired_files": acquired})
            verdict, code, summary = self.compare(root)
            self.assertEqual(summary["pairs"], list(range(4)))
            self.assertEqual((verdict, code), ("INCONCLUSIVE", EXIT_INCONCLUSIVE))

            acquired += ["results/pair4-base.json", "results/pair4-branch.json"]
            bench.write_manifest(root, {"pairs": 5, "acquired_files": acquired})
            verdict, code, summary = self.compare(root)
            self.assertEqual(summary["pairs"], list(range(5)))
            self.assertEqual((verdict, code), ("NO WIN", 0))

    def test_invalid_or_unfulfilled_declared_pair_count_is_inconclusive(self):
        for declared in (True, False, None, 0, -1, 4.0, "4", [], {}, 10**100):
            with self.subTest(declared=declared), tempfile.TemporaryDirectory() as folder:
                root = self.build(Path(folder) / "r", range(4),
                                  manifest={"pairs": declared})
                verdict, code, summary = self.compare(root)
                self.assertEqual((verdict, code), ("INCONCLUSIVE", EXIT_INCONCLUSIVE))
                self.assertNotIn("metrics", summary)

    def test_non_contiguous_pair_ids_are_inconclusive_not_a_win(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", [0, 2, 4, 6])
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("INCONCLUSIVE", EXIT_INCONCLUSIVE))

    def test_too_few_pairs_are_inconclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(2))
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("INCONCLUSIVE", EXIT_INCONCLUSIVE))

    def test_one_regressing_pair_is_no_win(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4), branch_values={2: 120})
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("NO WIN", 0))

    def test_incomplete_pair_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4), skip={(3, "branch")})
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("ERROR", EXIT_INCONCLUSIVE))

    def test_hash_mismatch_between_arms_fails_the_oracle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4), hashes={"branch": "bbb"})
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("HASH MISMATCH", EXIT_HASH_MISMATCH))

    def test_missing_job_exit_code_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4), exit_code=None)
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("ERROR", EXIT_INCONCLUSIVE))

    def test_comparison_uses_only_files_acquired_for_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4))
            artifacts = sorted(p.relative_to(root).as_posix() for p in (root / "results").iterdir())
            for files, expected_runs, expected_result in (
                ([], 0, ("ERROR", EXIT_INCONCLUSIVE)),
                (artifacts, 8, ("ERROR", EXIT_INCONCLUSIVE)),
                (artifacts + ["exit-code.txt"], 8, ("WIN", 0)),
            ):
                with self.subTest(files=files):
                    (root / "manifest.json").write_text(json.dumps({"acquired_files": files}))
                    verdict, code, summary = self.compare(root)
                    self.assertEqual((verdict, code), expected_result)
                    self.assertEqual(len(summary["runs"]), expected_runs)

    def test_failed_rerun_cannot_compare_results_from_the_previous_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", range(4))
            artifacts = sorted(p.relative_to(root).as_posix() for p in (root / "results").iterdir())
            bench.write_manifest(root, {"acquired_files": artifacts + ["exit-code.txt"]})
            with (
                mock.patch.object(bench, "resolve_bench_spec", return_value=("save_codec_bench", "package", [])),
                mock.patch.object(bench, "resolve_base_sha", return_value="new-base"),
                mock.patch.object(bench, "local_git", return_value="new-head"),
                mock.patch.object(bench.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "")),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(SystemExit, "testbox warmup failed"),
            ):
                bench.main(["run", "--label", "rerun", "--results-dir", str(root)])
            verdict, code, summary = self.compare(root)
            self.assertEqual((verdict, code), ("ERROR", EXIT_INCONCLUSIVE))
            self.assertEqual(summary["runs"], [])

    def test_callgrind_uses_exact_acquired_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.build(Path(folder) / "r", [])
            acquired = ["exit-code.txt"]
            for arm, ir in (("base", 200), ("branch", 190)):
                name = f"callgrind-{arm}.json"
                (root / "results" / name).write_text('{"output_hash": "same"}')
                (root / "results" / f"{name}.summary").write_text(f"summary: {ir}\n")
                (root / "results" / f"{name}.callgrind.out").write_text("summary: 100\n")
                (root / name).write_text('{"output_hash": "same"}')
                acquired.extend((f"results/{name}", f"results/{name}.summary"))
            bench.write_manifest(root, {"callgrind": True, "pairs": 5, "acquired_files": acquired})
            verdict, code, summary = self.compare(root)
            self.assertEqual((verdict, code), ("CALLGRIND COMPLETE", 0))
            self.assertEqual(summary["callgrind_ir"], {"base": 200, "branch": 190})

            (root / "results" / "callgrind-base.json").unlink()
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("ERROR", EXIT_INCONCLUSIVE))

    def test_identical_binaries_cannot_win(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = {"binary_sha256": {"base": "same", "branch": "same"}}
            root = self.build(Path(folder) / "r", range(4), manifest=manifest)
            verdict, code, summary = self.compare(root)
            self.assertEqual((verdict, code), ("NO WIN", 0))
            self.assertTrue(summary["identical_binaries"])

    def test_missing_results_dir_is_a_clean_error_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "no-such" / "typo"
            verdict, code, _summary = self.compare(root)
            self.assertEqual((verdict, code), ("ERROR", EXIT_INCONCLUSIVE))
            self.assertTrue((root / "compare.json").is_file())


if __name__ == "__main__":
    unittest.main()
