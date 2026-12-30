"""The restart parts of tools/regions_world_check.py and the UUID conservation of tools/world_entities.py, on small
hand-made inputs (no server): python3 -m unittest tests.test_regions_world_check_restart"""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import regions_world_check as rwc
from tools import world_entities as we
from tools import world_players as wp

OW, END = 'minecraft:overworld', 'minecraft:the_end'


def rec(dim=OW, pos=(0, 64, 0), inventory='aa'):
    return {'dimension': dim, 'position': pos, 'inventory': inventory, 'items': 1}


def entity(uuid, kind='villager', persistent=True):
    return {'kind': kind, 'uuid': uuid, 'persistent': persistent}


class PlayerFiles(unittest.TestCase):
    def test_a_saved_file_is_read_back_and_a_damaged_one_is_an_error_not_a_pass(self):
        def nbt(dim, pos, slots):
            doubles = [struct.pack('>d', v) for v in pos]
            inventory = ('list', 10, [('compound', [(3, b'Slot', struct.pack('>i', i))]) for i in range(slots)])
            return ('compound', [(9, b'Pos', ('list', 6, doubles)), (8, b'Dimension', struct.pack('>H', len(dim)) + dim.encode()),
                                 (9, b'Inventory', inventory)])
        with tempfile.TemporaryDirectory() as d:
            world = Path(d)
            (world / 'players' / 'data').mkdir(parents=True)
            (world / 'players' / 'data' / f'{wp.offline_uuid("Bot0")}.dat').write_bytes(wp.write_nbt(b'', nbt(END, (10.4, 70.0, -3.6), 3)))
            (world / 'players' / 'data' / f'{wp.offline_uuid("Bot1")}.dat').write_bytes(b'not gzip')
            snap = rwc.player_snapshot(world, ['Bot0', 'Bot1', 'Bot2'])
        self.assertEqual((snap['Bot0']['dimension'], snap['Bot0']['position'], snap['Bot0']['items']), (END, (10, 70, -4), 3))
        self.assertIn('error', snap['Bot1'])
        self.assertNotIn('Bot2', snap)
        self.assertEqual(set(rwc.missing_files(snap, ['Bot0', 'Bot1', 'Bot2'])), {'Bot1', 'Bot2'})

    def test_a_record_with_no_inventory_cannot_be_compared(self):
        self.assertEqual(rwc.unusable(rec(inventory=None)), 'no inventory saved')
        same = {'Bot0': rec(inventory=None)}
        self.assertEqual(rwc.snapshot_differences(same, dict(same), ['Bot0']), {'Bot0': {'unreadable': 'no inventory saved'}})


class Differences(unittest.TestCase):
    def test_only_the_named_players_are_compared_and_each_changed_field_is_named(self):
        before = {'A': rec(), 'B': rec(pos=(0, 64, 0)), 'C': rec(), 'Dead': rec()}
        after = {'A': rec(pos=(1, 64, 1)), 'B': rec(dim=END, pos=(3, 64, 4), inventory='bb'), 'Dead': rec(inventory='zz')}
        self.assertEqual(rwc.snapshot_differences(before, after, ['A', 'B', 'C', 'D']), {
            'B': {'dimension': (OW, END), 'position_delta': 5.0, 'inventory': ('aa', 'bb')},
            'C': {'missing': ['after']}, 'D': {'missing': ['before', 'after']}})


class Logins(unittest.TestCase):
    LINES = [
        '[02:02:34] [Server thread/INFO]: Bot14[/127.0.0.1:44724] logged in with entity id 220 at (369.9, 169.0, -77.0)',
        '[02:02:35] [Server thread/INFO]: Bot14[/127.0.0.1:44725] logged in with entity id 221 at (0.0, 80.0, 0.0)',
        '[02:02:36] [Server thread/INFO]: Bot15[/127.0.0.1:1] logged in with entity id 3 at (-60.0, 84.0, 60.0)',
    ]

    def test_the_first_login_line_of_a_player_is_the_login(self):
        self.assertEqual(rwc.parse_logins(self.LINES), {'Bot14': (369.9, 169.0, -77.0), 'Bot15': (-60.0, 84.0, 60.0)})

    def test_a_missing_login_or_a_login_far_from_the_saved_place_differs(self):
        saved = {'Bot14': rec(pos=(370, 169, -77)), 'Bot15': rec(pos=(-60, 84, 0)), 'Bot16': rec()}
        bad = rwc.login_differences(saved, rwc.parse_logins(self.LINES), ['Bot14', 'Bot15', 'Bot16', 'Bot17'])
        self.assertEqual(set(bad), {'Bot15', 'Bot16', 'Bot17'})
        self.assertEqual(bad['Bot15']['position_delta'], 60.0)
        self.assertEqual(bad['Bot16'], {'no_login': True})


class Deaths(unittest.TestCase):
    def test_deaths_are_named_with_their_cause_and_joins_chat_and_advancements_are_not_deaths(self):
        lines = [
            '[02:14:01] [Server thread/INFO]: System chat: Bot6 was slain by Enderman',
            '[02:14:02] [Server thread/INFO]: System chat: Bot7 joined the game',
            '[02:14:03] [Server thread/INFO]: System chat: Bot7 has made the advancement [Monster Hunter]',
            '[02:14:04] [Server thread/INFO]: [Not Secure] <Bot6> I was slain by nobody',
            '[02:14:05] [Server thread/INFO]: System chat: Bot8 fell from a high place',
            '[02:14:06] [Server thread/INFO]: System chat: Stranger drowned',
        ]
        self.assertEqual(rwc.parse_deaths(lines, ['Bot6', 'Bot7', 'Bot8']), [
            {'player': 'Bot6', 'cause': 'was slain by Enderman', 'time': '02:14:01'},
            {'player': 'Bot8', 'cause': 'fell from a high place', 'time': '02:14:05'}])


class EntityConservation(unittest.TestCase):
    STATS = {'files': 2, 'external_chunks': 0}

    def test_saved_markers_are_conserved_but_dropped_items_may_disappear(self):
        tool = Path(we.__file__)

        def world(root, entities):
            folder = root / 'dimensions' / 'minecraft' / 'overworld' / 'entities'
            folder.mkdir(parents=True)
            data = b'\x0a\x00\x00\x09\x00\x08Entities\x0a' + struct.pack('>I', len(entities))
            for uuid, kind in entities:
                name = ('minecraft:' + kind).encode()
                data += (b'\x08\x00\x02id' + struct.pack('>H', len(name)) + name
                         + b'\x0b\x00\x04UUID' + struct.pack('>5I', 4, uuid, 0, 0, 0) + b'\x00')
            data += b'\x00'
            (folder / 'r.0.0.mca').write_bytes(
                struct.pack('>I', 513).ljust(8192, b'\x00')
                + (struct.pack('>IB', len(data) + 1, 3) + data).ljust(4096, b'\x00'))

        def run(*args):
            return subprocess.run([sys.executable, str(tool), *map(str, args)],
                                  capture_output=True, text=True, timeout=15)

        marker, stand, item = (1, 'marker'), (2, 'armor_stand'), (3, 'item')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            snapshots = {
                'before': [marker, stand, item], 'lost-marker': [stand, item],
                'lost-item': [marker, stand], 'lost-stand': [marker, item],
            }
            for name, entities in snapshots.items():
                world(root / name, entities)
                result = run('count', root / name, '--json', root / (name + '.json'))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            for name, lost_kinds in (
                ('before', {}), ('lost-marker', {'marker': 1}),
                ('lost-item', {}), ('lost-stand', {'armor_stand': 1}),
            ):
                with self.subTest(snapshot=name):
                    result = run('compare', root / 'before.json', root / (name + '.json'))
                    self.assertEqual(result.returncode, int(bool(lost_kinds)), result.stdout + result.stderr)
                    report = json.loads(result.stdout)
                    self.assertEqual(report['lost_kinds'], lost_kinds)
                    self.assertEqual(report['lost'], sum(lost_kinds.values()))

            with self.subTest(snapshot='count classifications'):
                counted = json.loads((root / 'before.json').read_text())[OW]
                self.assertEqual({e['kind']: e['persistent'] for e in counted},
                                 {'marker': True, 'armor_stand': True, 'item': False})

    def test_incomplete_occupied_locations_cannot_publish_a_census(self):
        def chunk(uuid):
            kind = b'minecraft:armor_stand'
            data = (b'\x0a\x00\x00\x09\x00\x08Entities\x0a\x00\x00\x00\x01'
                    b'\x08\x00\x02id' + struct.pack('>H', len(kind)) + kind
                    + b'\x0b\x00\x04UUID' + struct.pack('>5I', 4, uuid, 0, 0, 0) + b'\x00\x00')
            return (struct.pack('>IB', len(data) + 1, 3) + data).ljust(4096, b'\0')

        def run(*args, tool=we.__file__):
            return subprocess.run([sys.executable, str(tool), *map(str, args)],
                                  capture_output=True, text=True, timeout=15)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            world = root / 'world'
            entities = world / 'entities'
            entities.mkdir(parents=True)
            region = entities / 'r.0.0.mca'
            snapshot = root / 'before.json'
            after = root / 'after.json'
            header = bytearray(8192)
            struct.pack_into('>II', header, 0, 513, 769)
            region.write_bytes(header + chunk(1) + chunk(2))
            complete = run('count', world, '--json', snapshot)
            self.assertEqual(complete.returncode, 0, complete.stderr)
            before_bytes = snapshot.read_bytes()
            # A genuinely empty second slot is valid, and the original complete census notices the loss.
            struct.pack_into('>I', header, 4, 0)
            region.write_bytes(header + chunk(1) + chunk(2))
            empty = run('count', world, '--json', after)
            self.assertEqual(empty.returncode, 0, empty.stderr)
            comparison = run('compare', snapshot, after)
            self.assertEqual(comparison.returncode, 1, comparison.stderr)
            self.assertEqual(json.loads(comparison.stdout)['lost'], 1)
            for location in (1, 768):
                with self.subTest(location=location):
                    struct.pack_into('>I', header, 4, location)
                    region.write_bytes(header + chunk(1) + chunk(2))
                    missing = root / f'invalid-{location}.json'
                    rejected = run('count', world, '--json', missing)
                    self.assertEqual(rejected.returncode, 1, rejected.stdout + rejected.stderr)
                    self.assertIn(region.name, rejected.stderr)
                    self.assertIn('(1, 0)', rejected.stderr)
                    self.assertFalse(missing.exists())
                    existing = run('count', world, '--json', snapshot)
                    self.assertEqual(existing.returncode, 1, existing.stdout + existing.stderr)
                    self.assertEqual(snapshot.read_bytes(), before_bytes)
                    # Inspection remains intentionally permissive, unlike a complete census.
                    listing = run(region, tool=we.anvil_dump.__file__)
                    self.assertEqual(listing.returncode, 0, listing.stderr)
                    self.assertEqual(json.loads(listing.stdout), [[0, 0]] if location == 1 else [[0, 0], [1, 0]])
                    with self.assertRaises(ValueError):
                        list(we.anvil_dump.region_payloads(region, strict_inline=True))

    def test_external_entity_chunks_are_counted_and_missing_sidecars_fail(self):
        tool = Path(we.__file__)

        def chunk(uuid, external=False):
            kind = b'minecraft:armor_stand'
            root = (b'\x0a\x00\x00\x09\x00\x08Entities\x0a\x00\x00\x00\x01'
                    b'\x08\x00\x02id' + struct.pack('>H', len(kind)) + kind
                    + b'\x0b\x00\x04UUID' + struct.pack('>5I', 4, uuid, 0, 0, 0) + b'\x00')
            if external:
                # An uncompressed payload too large for the region's 255-sector limit.
                extra = bytes(255 * 4096)
                root += b'\x07\x00\x05extra' + struct.pack('>I', len(extra)) + extra
            return root + b'\x00'

        def world(root, with_external):
            folder = root / 'entities'
            folder.mkdir(parents=True)
            header = bytearray(8192)
            struct.pack_into('>I', header, 30 * 4, 513)
            data = chunk(1)
            contents = (struct.pack('>IB', len(data) + 1, 3) + data).ljust(4096, b'\x00')
            sidecar = folder / 'c.-33.32.mcc'  # region (-2, 1), slot (31, 0)
            if with_external:
                struct.pack_into('>I', header, 31 * 4, 769)
                contents += struct.pack('>IB', 1, 0x83).ljust(4096, b'\x00')
                sidecar.write_bytes(chunk(2, external=True))
            (folder / 'r.-2.1.mca').write_bytes(header + contents)
            return sidecar

        def run(*args):
            return subprocess.run([sys.executable, str(tool), *map(str, args)],
                                  capture_output=True, text=True, timeout=15)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before, after = root / 'before', root / 'after'
            before_json, after_json = root / 'before.json', root / 'after.json'
            sidecar = world(before, with_external=True)
            world(after, with_external=False)
            for path, output in ((before, before_json), (after, after_json)):
                result = run('count', path, '--json', output)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(json.loads(before_json.read_text())[OW]), 2)
            result = run('compare', before_json, after_json)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)['lost'], 1)

            sidecar.unlink()
            missing_json = root / 'missing.json'
            missing = run('count', before, '--json', missing_json)
            self.assertEqual(missing.returncode, 1, missing.stdout + missing.stderr)
            self.assertIn(sidecar.name, missing.stderr)
            self.assertFalse(missing_json.exists())

    def test_a_persistent_entity_that_moved_to_another_dimension_is_kept_and_a_missing_one_is_lost(self):
        before = {OW: [entity('u1'), entity('u2', 'cow'), entity('u3', 'zombie', persistent=False)], END: []}
        after = {OW: [entity('u1')], END: [entity('u2', 'cow')]}
        got = we.conservation(before, after, self.STATS, self.STATS)
        self.assertEqual((got['lost'], got['data_problems'], got['duplicates_after']), (0, [], 0))
        after[END] = []
        got = we.conservation(before, after, self.STATS, self.STATS)
        self.assertEqual((got['lost'], got['lost_kinds']), (1, {'cow': 1}))

    def test_aquatic_despawns_exclude_pets_and_bucketed_mobs(self):
        def tracked(kind, *fields):
            name = ('minecraft:' + kind).encode()
            tag = ('compound', [(8, b'id', struct.pack('>H', len(name)) + name), *fields])
            return we.entity_facts(tag)[2]

        self.assertFalse(tracked('axolotl'))
        self.assertTrue(tracked('axolotl', (1, b'FromBucket', b'\x01'), (1, b'PersistenceRequired', b'\x00')))
        self.assertFalse(tracked('nautilus'))
        self.assertTrue(tracked('nautilus', (11, b'Owner', bytes(20))))

    def test_a_new_entity_without_a_uuid_fails_the_restart(self):
        got = we.conservation({OW: [entity('u1')]}, {OW: [entity('u1'), entity(None)]}, self.STATS, self.STATS)
        self.assertTrue(any('no UUID after' in p for p in got['data_problems']))

    def test_a_uuid_saved_in_two_dimensions_or_twice_is_a_duplicate(self):
        found = {OW: [entity('u1'), entity('u1')], END: [entity('u1'), entity('u9')]}
        self.assertEqual(sorted(len(v) for v in we.duplicates(found).values()), [3])
        got = we.conservation({OW: [entity('u9')]}, found, self.STATS, self.STATS)
        self.assertEqual((got['duplicates_before'], got['duplicates_after']), (0, 1))

    def test_reads_nested_custom_dimensions_and_prefers_modern_builtin_paths(self):
        def region(world, dimension, uuid):
            # A single uncompressed chunk with one cow.
            nbt = (b'\x0a\x00\x00\x09\x00\x08Entities\x0a\x00\x00\x00\x01'
                   b'\x08\x00\x02id\x00\x0dminecraft:cow\x0b\x00\x04UUID'
                   + struct.pack('>5I', 4, *uuid) + b'\x00\x00')
            folder = world / dimension / 'entities'
            folder.mkdir(parents=True)
            path = folder / 'r.0.0.mca'
            path.write_bytes(struct.pack('>I', 513).ljust(8192, b'\0')
                             + (struct.pack('>IB', len(nbt) + 1, 3) + nbt).ljust(4096, b'\0'))
            return path

        custom = 'fixture:outer/inner'
        nether = 'minecraft:the_nether'
        with tempfile.TemporaryDirectory() as root:
            world = Path(root)
            region(world, 'dimensions/minecraft/the_end', (1, 2, 3, 4))
            region(world, 'DIM1', (9, 9, 9, 9))
            region(world, 'DIM-1', (5, 6, 7, 8))
            custom_file = region(world, 'dimensions/fixture/outer/inner', (10, 11, 12, 13))
            before_stats, after_stats = {}, {}
            before = we.read_world(world, before_stats)
            custom_file.unlink()
            after = we.read_world(world, after_stats)

        self.assertEqual(before[END], [entity('00000001-00000002-00000003-00000004', 'cow')])
        self.assertEqual(before[nether], [entity('00000005-00000006-00000007-00000008', 'cow')])
        self.assertEqual(before[custom], [entity('0000000a-0000000b-0000000c-0000000d', 'cow')])
        self.assertEqual((before_stats['files'], after_stats['files']), (3, 2))
        report = we.conservation(before, after, before_stats, after_stats)
        self.assertEqual(report['compare'][custom]['lost_kinds'], {'cow': 1})
        self.assertEqual((report['lost'], report['data_problems']), (1, []))

    def test_no_data_is_never_a_pass(self):
        # Nothing persistent before, no entity file, chunks left unread and an entity with no UUID are each a problem.
        self.assertTrue(we.conservation({OW: []}, {OW: []}, self.STATS, self.STATS)['data_problems'])
        got = we.conservation({OW: [entity('u1')]}, {OW: [entity('u1')]}, {'files': 0, 'external_chunks': 2}, self.STATS)
        self.assertEqual(len(got['data_problems']), 2)
        got = we.conservation({OW: [entity(None)]}, {OW: [entity(None)]}, self.STATS, self.STATS)
        self.assertTrue(any('no UUID' in p for p in got['data_problems']))


if __name__ == '__main__':
    unittest.main()
