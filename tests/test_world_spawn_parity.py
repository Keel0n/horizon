import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from tools import test_world_spawn_parity as spawn
from tests.environment import patched_environment

LOCK = {'minecraft': {'server_sha1': 'a' * 40}}
COMMAND = ['java', '-Xmx2g', '-Dmax.bg.threads=1', '-cp', '/one/server.jar', 'net.minecraft.server.Main', 'nogui']


def cache(environment, lock=LOCK, command=COMMAND, classpath='/one/server.jar', java='openjdk version "25"'):
    version = subprocess.CompletedProcess([], 0, stdout='', stderr=java)
    with patched_environment(environment, clear=True), mock.patch.object(spawn.subprocess, 'run',
                                                                                return_value=version):
        return spawn.vanilla_cache(lock, command, classpath)


class VanillaCacheTests(unittest.TestCase):
    def test_only_under_oracle_reuse(self):
        self.assertIsNone(cache({}))
        self.assertIsNone(cache({'PARITY_SHIM_CACHE': '/cache', 'PARITY_JAVA_CACHE': '0'}))
        self.assertEqual(cache({'PARITY_SHIM_CACHE': '/cache'})(4242).parent, Path('/cache'))

    def test_key_holds_what_vanilla_depends_on(self):
        reuse = {'PARITY_SHIM_CACHE': '/cache'}
        record = cache(reuse)
        self.assertEqual(record(4242), record(4242))
        self.assertNotEqual(record(4242), record(777))
        # The classpath's place on this machine isn't part of it: verify_artifacts checked the jars.
        moved = ['/two/server.jar' if part == '/one/server.jar' else part for part in COMMAND]
        self.assertEqual(cache(reuse, command=moved, classpath='/two/server.jar')(4242), record(4242))
        self.assertNotEqual(cache(reuse, lock={'minecraft': {'server_sha1': 'b' * 40}})(4242), record(4242))
        self.assertNotEqual(cache(reuse, java='openjdk version "26"')(4242), record(4242))
        threads = [part.replace('threads=1', 'threads=2') for part in COMMAND]
        self.assertNotEqual(cache(reuse, command=threads)(4242), record(4242))

    def test_properties_leave_out_the_port(self):
        self.assertNotIn('server-port', spawn.properties(4242))
        self.assertEqual(spawn.properties(4242)['level-seed'], '4242')


class UsualSpawnTests(unittest.TestCase):
    def test_the_spawn_vanilla_gives_twice_counts(self):
        low, high, other = (0, 67, 0), (0, 71, 0), (0, 64, 0)
        for first, more, usual, left in (
                (high, [low, low], low, 0),
                (high, [high, low], high, 1),  # settled by the second world
                (high, [low, high], high, 0),
                (high, [low, other], high, 0)):
            worlds = iter(more)
            self.assertEqual(spawn.usual_spawn(first, lambda: next(worlds)), usual)
            self.assertEqual(len(list(worlds)), left)

    def test_passing_seed_cleanup_keeps_worlds_for_a_failing_longer_seed(self):
        seeds = [4242, 42]
        origins = {seed: (0, 0, 0, 0) for seed in seeds}

        def world_spawn(_command, directory, seed, name):
            directory.mkdir()
            return (0, 65, 0) if seed == 4242 and name.startswith('vanilla-') else (0, 64, 0)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build = root / spawn.NAME / 'fixture'
            with (
                # Create the failing seed's worlds before the passing seed is cleaned up.
                mock.patch('sys.argv', ['world_spawn', '--seed', '4242', '--seed', '42', '--jobs', '1']),
                mock.patch.object(spawn.base, 'verify_artifacts', return_value=(
                    {'minecraft': {'java_major': 25}}, {'server': 'fixture.jar'}, [],
                )),
                mock.patch.object(spawn.lab, 'LOCAL', root),
                mock.patch.object(spawn.lab, 'game_env', return_value={}),
                mock.patch.object(spawn.parity_shard, 'label', return_value='fixture'),
                mock.patch.object(spawn.parity_shard, 'shard', side_effect=list),
                mock.patch.object(spawn.oh, 'run_logged'),
                mock.patch.object(spawn, 'origins', return_value=(origins, origins)),
                mock.patch.object(spawn, 'vanilla_cache', return_value=None),
                mock.patch.object(spawn, 'world_spawn', side_effect=world_spawn),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(SystemExit) as failed,
            ):
                spawn.main()

            self.assertEqual(failed.exception.code, 1)
            self.assertFalse((build / 'horizon-42').exists())
            self.assertFalse((build / 'vanilla-42-1').exists())
            self.assertTrue((build / 'horizon-4242').is_dir())
            self.assertTrue((build / 'vanilla-4242-1').is_dir())
            self.assertTrue((build / 'vanilla-4242-2').is_dir())


if __name__ == '__main__':
    unittest.main()
