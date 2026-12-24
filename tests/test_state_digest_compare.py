"""Unit tests for tools/state_digest_compare.py."""
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import state_digest_compare as compare


def _digest_line(
    tick,
    *,
    entities='2:0000000000000001',
    randoms='2:0000000000000002',
    block_entities='0:0000000000000003',
    players='1:0000000000000004',
    seats='1:0000000000000005',
    retained='0:0000000000000006',
    level_random='000000000001/None/0',
    counters='10/10',
    scheduled='0/0:0000000000000007',
    run='1',
    dim='minecraft:overworld',
):
    return (
        f'tick={tick} dim={dim} run={run} '
        f'entities={entities} randoms={randoms} block_entities={block_entities} '
        f'players={players} seats={seats} retained={retained} '
        f'level_random={level_random} counters={counters} scheduled={scheduled}\n'
    )


class StateDigestCompareTests(unittest.TestCase):
    def _write_pair(self, text_a, text_b):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pa = Path(tmp.name) / 'a.txt'
        pb = Path(tmp.name) / 'b.txt'
        pa.write_text(text_a)
        pb.write_text(text_b)
        return str(pa), str(pb)

    def test_identical_digests_with_new_groups_pass(self):
        body = (
            _digest_line(1)
            + '  p guest:0001 name=Alice0 id=5 placed=true ticks=10 vehicle=Some(20)\n'
            + '  s player_seat:guest:0001 vehicle=20 order=1\n'
            + '  cost_total_ns=100 lines=1\n'
        )
        pa, pb = self._write_pair(body, body)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = compare.main([pa, pb])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn('players         identical', out)
        self.assertIn('seats           identical', out)
        self.assertIn('retained        identical', out)
        self.assertIn('IDENTICAL', out)

    def test_names_earliest_differing_group_and_component(self):
        text_a = (
            _digest_line(1)
            + '  p guest:0001 name=Alice0 id=5 placed=true ticks=10 vehicle=Some(20)\n'
            + '  s player_seat:guest:0001 vehicle=20 order=1\n'
            + _digest_line(2)
            + '  p guest:0001 name=Alice0 id=5 placed=true ticks=11 vehicle=Some(20)\n'
            + '  s player_seat:guest:0001 vehicle=20 order=1\n'
        )
        text_b = (
            _digest_line(1, seats='1:000000000000dead')
            + '  p guest:0001 name=Alice0 id=5 placed=true ticks=10 vehicle=Some(20)\n'
            + '  s player_seat:guest:0001 vehicle=21 order=1\n'
            + _digest_line(2, players='1:000000000000beef', seats='1:000000000000dead')
            + '  p guest:0001 name=Alice0 id=5 placed=true ticks=12 vehicle=Some(20)\n'
            + '  s player_seat:guest:0001 vehicle=21 order=1\n'
        )
        pa, pb = self._write_pair(text_a, text_b)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = compare.main([pa, pb])
        self.assertEqual(rc, 1)
        out = buf.getvalue()
        self.assertIn('earliest differing group: seats at step 1 (tick 1)', out)
        self.assertIn('s player_seat:guest:0001 (vehicle: 20 vs 21)', out)
        self.assertIn('p guest:0001 (ticks: 11 vs 12)', out)
        self.assertIn('DIFFERENT', out)

    def test_ignore_group_skips_known_difference(self):
        text_a = _digest_line(1, retained='1:0000000000000011') + '  r off_level:8 kind=mob removed=false\n'
        text_b = _digest_line(1, retained='1:0000000000000022') + '  r off_level:8 kind=mob removed=true\n'
        pa, pb = self._write_pair(text_a, text_b)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = compare.main([pa, pb])
        self.assertEqual(rc, 1)
        self.assertIn('earliest differing group: retained at step 1 (tick 1)', buf.getvalue())
        self.assertIn('r off_level:8 (removed: false vs true)', buf.getvalue())

        buf_ignored = io.StringIO()
        with redirect_stdout(buf_ignored):
            rc_ignored = compare.main([pa, pb, '--ignore-group', 'retained'])
        self.assertEqual(rc_ignored, 0)
        self.assertIn('IDENTICAL', buf_ignored.getvalue())

    def test_no_running_records_fails_instead_of_identical(self):
        for text_a, text_b in (
            ('', ''),
            (_digest_line(1, run='0'), _digest_line(1, run='0')),
            (_digest_line(1), ''),
        ):
            pa, pb = self._write_pair(text_a, text_b)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = compare.main([pa, pb])
            self.assertEqual(rc, 1)
            out = buf.getvalue()
            self.assertIn('no running records', out)
            self.assertNotIn('IDENTICAL', out)
        same, _earliest, _per_group, missing = compare.compare_digests([], [])
        self.assertFalse(same)
        self.assertTrue(missing)

    def test_one_sided_details_are_not_reported_as_only_in(self):
        text_a = (
            _digest_line(1)
            + '  p guest:0001 name=Alice0 id=5 placed=true ticks=10 vehicle=Some(20)\n'
        )
        text_b = _digest_line(1, players='1:000000000000beef')
        pa, pb = self._write_pair(text_a, text_b)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = compare.main([pa, pb])
        self.assertEqual(rc, 1)
        out = buf.getvalue()
        self.assertIn('players', out)
        self.assertIn('DIFFERENT', out)
        self.assertNotIn('(only in A)', out)
        self.assertNotIn('(only in B)', out)
        self.assertNotIn('p guest:0001', out)

    def test_one_sided_detail_names_the_component_when_the_other_group_is_empty(self):
        empty = _digest_line(1, seats='0:0000000000000001')
        occupied = _digest_line(1, seats='1:0000000000000002') + '  s player_seat:guest:0001 vehicle=20 order=1\n'
        for side, left, right in (('A', occupied, empty), ('B', empty, occupied)):
            with self.subTest(side=side):
                pa, pb = self._write_pair(left, right)
                result = subprocess.run(
                    [sys.executable, TOOLS_DIR / 'state_digest_compare.py', pa, pb],
                    capture_output=True, encoding='utf-8', timeout=15,
                )
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn(f'first differing component: s player_seat:guest:0001 (only in {side})', result.stdout)


class PlayerDigestCompareCliTests(unittest.TestCase):
    def compare_runs(self, left, right):
        players = "Alice0 Pos [16.5d, 70.0d, 9.5d]\nAlice0 Health 20.0f\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, digest in (("left", left), ("right", right)):
                run = root / name
                run.mkdir()
                (run / "digest.txt").write_text(digest, encoding="utf-8")
                (run / "players.txt").write_text(players, encoding="utf-8")
            return subprocess.run(
                [sys.executable, TOOLS_DIR / "state_digest_players.py", "--compare", root / "left", root / "right"],
                cwd=root, capture_output=True, encoding="utf-8", timeout=15,
            )

    def test_requires_at_least_one_stepped_level_comparison(self):
        for digest in ("", _digest_line(30, run="0")):
            with self.subTest(digest=digest):
                result = self.compare_runs(digest, digest)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("no stepped ticks were compared", result.stdout)

    def test_compares_stepped_levels_alongside_frozen_ones(self):
        frozen = _digest_line(31, run="0", dim="minecraft:the_nether")
        stepped = _digest_line(31)
        different = _digest_line(31, entities="2:000000000000beef")
        for right, status, verdict in ((stepped, 0, "IDENTICAL"), (different, 1, "DIFFERENT")):
            with self.subTest(status=status):
                result = self.compare_runs(frozen + stepped, frozen + right)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                self.assertIn("== minecraft:the_nether\nno stepped tick digested in this level", result.stdout)
                self.assertIn(verdict, result.stdout.splitlines())
                self.assertNotIn("no stepped ticks were compared", result.stdout)


if __name__ == '__main__':
    unittest.main()
