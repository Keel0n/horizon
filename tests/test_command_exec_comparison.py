"""Per-operation presence gates keep raw random counts and strict defaults."""
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import test_command_exec_parity as harness
from tools.test_command_exec_parity import compare, compare_strict, unordered_attributes


class CommandComparisonTests(unittest.TestCase):
    @staticmethod
    def record(count, accepted=True):
        return {'cmd': '/count', 'messages': [[[str(count), [None, False, False, False, False, False]]]],
                'results': [[accepted, count]]}

    def test_only_explicit_presence_accepts_different_positive_counts(self):
        left, right = self.record(7), self.record(19)
        originals = copy.deepcopy((left, right))
        self.assertIsNotNone(compare(left, right))
        self.assertIsNone(compare(left, right, 'positive_result'))
        self.assertEqual((left, right), originals)

    def test_presence_detects_missing_fire_and_accepts_empty_controls(self):
        positive, empty = self.record(7), self.record(0, False)
        self.assertIsNotNone(compare(positive, empty, 'positive_result'))
        self.assertIsNotNone(compare(empty, positive, 'positive_result'))
        self.assertIsNone(compare(empty, empty, 'positive_result'))

    def test_malformed_callbacks_cannot_pass_as_empty_counts(self):
        empty = self.record(0, False)
        for results in ([], [[False, 7]], [[True, -1]], [[True, True]], [[True, 1], [True, 2]]):
            bad = {**empty, 'results': results}
            self.assertIsNotNone(compare(bad, bad, 'positive_result'))

    def test_unknown_comparison_fails_loudly(self):
        with self.assertRaises(ValueError):
            compare(self.record(1), self.record(1), 'typo')

    def test_exact_callbacks_require_boolean_success_and_integer_value(self):
        expected = self.record(1)
        self.assertIsNone(compare(expected, copy.deepcopy(expected)))
        self.assertEqual(compare(expected, self.record(2)), 'messages')
        self.assertEqual(compare(expected, {**expected, 'results': [[True, 2]]}), 'results')
        for malformed in ([[True, True]], [[1, 1]], [[1, True]], [[True, 1.0]],
                          [[True]], [[True, 1, 2]], None):
            with self.subTest(malformed=malformed):
                bad = {**expected, 'results': malformed}
                self.assertEqual(compare(expected, bad), 'results')
                self.assertEqual(compare(bad, expected), 'results')
                self.assertEqual(compare(bad, bad), 'results')
        # State probes can have no callbacks; commands can return negative values or several callbacks.
        for valid in ([], [[True, -7]], [[False, 0], [True, 3]]):
            record = {**expected, 'results': valid}
            self.assertIsNone(compare(record, copy.deepcopy(record)))

    def test_exact_state_distinguishes_nested_booleans_from_numbers(self):
        expected = {'cmd': '#mob_repellent actor', 'messages': [], 'results': [],
                    'state': {'repellent': True, 'samples': [False, {'height': 1}]}}
        self.assertIsNone(compare(expected, copy.deepcopy(expected)))
        for wrong in ({'repellent': 1, 'samples': [False, {'height': 1}]},
                      {'repellent': False, 'samples': [False, {'height': 1}]},
                      {'repellent': True, 'samples': [0, {'height': 1}]},
                      {'repellent': True, 'samples': [False, {'height': True}]}):
            with self.subTest(wrong=wrong):
                self.assertEqual(compare(expected, {**expected, 'state': wrong}), 'state')
                self.assertEqual(compare({**expected, 'state': wrong}, expected), 'state')
        equivalent = copy.deepcopy(expected)
        equivalent['state']['samples'][1]['height'] = 1.0
        self.assertIsNone(compare(expected, equivalent))

    def test_debug_stop_ignores_only_valid_successful_timing_values(self):
        expected = {'cmd': '/debug stop', 'messages': [], 'results': [[True, 20]]}
        self.assertIsNone(compare(expected, {**expected, 'results': [[True, 25]]}))
        for wrong in ([[True, 20.0]], [[True, True]], [[1, 20]], [[False, 0]], [],
                      [[True, 20], [True, 25]]):
            with self.subTest(wrong=wrong):
                self.assertEqual(compare(expected, {**expected, 'results': wrong}), 'results')
        failed = {**expected, 'results': [[False, 0]]}
        self.assertIsNone(compare(failed, copy.deepcopy(failed)))

    def test_strict_merchant_records_keep_raw_feedback_and_distinguish_types(self):
        expected = {'cmd': '#merchant actor', 'messages': [], 'results': [[True, 1]],
                    'state': {'restocked': True, 'price': 1}}
        self.assertIsNone(compare_strict(expected, copy.deepcopy(expected)))
        for wrong in ({**expected, 'results': [[True, True]]},
                      {**expected, 'results': [[True, 1.0]]},
                      {**expected, 'state': {'restocked': 1, 'price': 1}},
                      {**expected, 'messages': [[['different', [None, False, False, False, False, False]]]]}):
            with self.subTest(wrong=wrong):
                self.assertEqual(compare_strict(expected, wrong), 'strict_record')
        equivalent = {**expected, 'state': {'restocked': True, 'price': 1.0}}
        self.assertIsNone(compare_strict(expected, equivalent))

    def test_domain_probe_keeps_failure_feedback_and_callbacks_exact(self):
        valid = {'cmd': '/execute unless data entity UUID VillagerData run data get entity UUID VillagerData.profession',
                 'messages': [], 'results': []}
        self.assertIsNone(compare(valid, copy.deepcopy(valid)))
        for invalid in ({**valid, 'results': [[True, 7]]},
                        {**valid, 'results': [[False, 0]]},
                        {**valid, 'messages': [[['missing data', [None, False, False, False, False, False]]]]}):
            with self.subTest(invalid=invalid):
                self.assertIsNotNone(compare(valid, invalid))

    def test_saved_data_feedback_styles_and_finalized_state_stay_exact(self):
        saved = self.record(3)
        saved['cmd'] = '/data get entity UUID VillagerData'
        saved['messages'][0][0][0] = '{profession:"minecraft:cleric",type:"minecraft:taiga",level:2}'
        finalized = self.record(1)
        finalized['cmd'] = '/data get entity UUID VillagerDataFinalized'
        for changed in ('profession:"minecraft:farmer"', 'type:"minecraft:plains"', 'level:1'):
            wrong = copy.deepcopy(saved)
            wrong['messages'][0][0][0] = changed
            self.assertEqual(compare(saved, wrong), 'messages')
        wrong_style = copy.deepcopy(saved)
        wrong_style['messages'][0][0][1][1] = True
        self.assertEqual(compare(saved, wrong_style), 'messages')
        self.assertEqual(compare(finalized, {**finalized, 'results': [[True, 0]]}), 'results')

class CommandReportTests(unittest.TestCase):
    def run_report(self, build, vanilla, rust, comparison=None, strict=False, limit=40,
                   expect_mismatch=True, allow_gaps=False):
        op = {'op': 'cmd', 'cmd': vanilla['cmd']}
        if comparison:
            op['comparison'] = comparison
        groups = [('report fixture', [op])]
        lock = json.loads(harness.lab.LOCK.read_text(encoding='utf-8'))

        # Substitute just the external compiler/game capture producers. The
        # actual main function reads these files, compares, prints and writes reports.
        def java(command, **_):
            if command[0] == 'java':
                Path(command[-2]).write_text(json.dumps(vanilla) + '\n', encoding='utf-8')
            elif command[0] != 'javac':
                self.fail(f'unexpected subprocess: {command}')
            return SimpleNamespace(returncode=0)

        def native(_, **kwargs):
            Path(kwargs['env']['HORIZON_COMMAND_OUTPUT']).write_text(json.dumps(rust) + '\n', encoding='utf-8')
            return SimpleNamespace(returncode=0)

        args = ['command_exec', '--work-dir', str(build), '--binary', harness.__file__,
                '--only', 'report fixture', '--limit', str(limit)]
        if strict:
            args.append('--merchant-gate-fixture')
        if allow_gaps:
            args.append('--allow-gaps')
        output = io.StringIO()
        with patch.object(harness.base, 'verify_artifacts', return_value=(lock, {'server': build / 'unused.jar'}, [])), \
                patch.object(harness.corpus_module, 'groups', return_value=groups), \
                patch.object(harness.corpus_module, 'group_setup', return_value=[]), \
                patch.dict(sys.modules, {'merchant_gate_corpus': SimpleNamespace(cases=lambda: [op])}), \
                patch.object(harness, 'subprocess', SimpleNamespace(run=java, STDOUT=subprocess.STDOUT)), \
                patch.object(harness, 'run_game', side_effect=native), patch.object(sys, 'argv', args), redirect_stdout(output):
            if expect_mismatch and not allow_gaps:
                with self.assertRaisesRegex(SystemExit, '1 command execution mismatches'):
                    harness.main()
            else:
                harness.main()
        return output.getvalue()

    def test_empty_selection_fails_before_preparing_or_running_either_lane(self):
        missing = ['--only', 'unmatched-command-group-fixture']
        cases = (
            (missing, None),
            ([*missing, '--reference-only'], None),
            ([*missing, '--prepare', '--allow-gaps'], None),
            ([], [('unrecorded fixture', [
                {'op': 'cmd', 'cmd': '/say setup', 'record': False},
                {'op': 'tick', 'n': 1},
            ])]),
            (['--reference-only'], []),
        )
        lock = json.loads(harness.lab.LOCK.read_text(encoding='utf-8'))
        for flags, groups in cases:
            with self.subTest(flags=flags, groups=groups), tempfile.TemporaryDirectory() as tmp:
                build = Path(tmp)
                calls = []
                args = ['command_exec', '--work-dir', str(build), '--binary', harness.__file__, *flags]
                if groups is not None:
                    source = build / 'groups.json'
                    source.write_text(json.dumps(groups), encoding='utf-8')
                    args.extend(['--groups-file', str(source)])
                # A prior successful report must not survive the rejected selection.
                report = build / 'report.json'
                report.write_text('{}', encoding='utf-8')

                def artifacts():
                    calls.append('verify')
                    return lock, {'server': build / 'unused.jar'}, []

                def java(command, **_):
                    calls.append(command[0])
                    if command[0] == 'java':
                        Path(command[-2]).write_text('', encoding='utf-8')
                    elif command[0] != 'javac':
                        self.fail(f'unexpected subprocess: {command}')
                    return SimpleNamespace(returncode=0)

                def native(_, **kwargs):
                    calls.append('game')
                    Path(kwargs['env']['HORIZON_COMMAND_OUTPUT']).write_text('', encoding='utf-8')
                    return SimpleNamespace(returncode=0)

                errors = io.StringIO()
                with patch.object(harness.lab, 'prepare', side_effect=lambda: calls.append('prepare')), \
                        patch.object(harness.base, 'verify_artifacts', side_effect=artifacts), \
                        patch.object(harness.seed_agent, 'java_option', return_value='-Dsynthetic=true'), \
                        patch.object(harness, 'subprocess', SimpleNamespace(run=java, STDOUT=subprocess.STDOUT)), \
                        patch.object(harness, 'run_game', side_effect=native), \
                        patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()), redirect_stderr(errors):
                    with self.assertRaises(SystemExit) as failure:
                        harness.main()
                self.assertEqual(failure.exception.code, 2)
                self.assertIn('no recorded operations', errors.getvalue())
                self.assertEqual(calls, [])
                self.assertFalse(report.exists())

    def test_missing_results_writes_mismatch_and_report(self):
        expected = CommandComparisonTests.record(1)
        cases = ((None, False, 40, 'results'), (None, True, 40, 'strict_record'),
                 ('positive_result', False, 0, 'positive_result'),
                 ('positive_result', False, 40, 'positive_result'),
                 ('vanilla_help', False, 0, 'vanilla_help'))
        for comparison, strict, limit, kind in cases:
            for missing_side in ('vanilla', 'rust'):
                with self.subTest(comparison=comparison, strict=strict, limit=limit, missing=missing_side), \
                        tempfile.TemporaryDirectory() as tmp:
                    build = Path(tmp)
                    valid = copy.deepcopy(expected)
                    if comparison == 'vanilla_help':
                        valid['cmd'] = '/help'
                        valid['messages'] = [[['/say text', [None, False, False, False, False, False]]]]
                        # If the raw vanilla result is absent, exact validation still classifies it as results.
                        actual_kind = 'results' if missing_side == 'vanilla' else 'vanilla_help'
                    else:
                        actual_kind = kind
                    missing = {key: value for key, value in valid.items() if key != 'results'}
                    vanilla, rust = (missing, valid) if missing_side == 'vanilla' else (valid, missing)
                    output = self.run_report(build, vanilla, rust, comparison, strict, limit)
                    mismatch = json.loads((build / 'mismatches.jsonl').read_text(encoding='utf-8'))
                    self.assertEqual(mismatch['kind'], actual_kind)
                    self.assertEqual((mismatch['vanilla'], mismatch['rust']), (vanilla, rust))
                    report = json.loads((build / 'report.json').read_text(encoding='utf-8'))
                    self.assertEqual((report['commands'], report['mismatches']), (1, 1))
                    if comparison:
                        self.assertEqual(report['comparison_overrides'], [{
                            'cmd': valid['cmd'], 'comparison': comparison,
                            'vanilla_results': vanilla.get('results'), 'rust_results': rust.get('results'),
                        }])
                    else:
                        self.assertEqual(report['comparison_overrides'], [])
                    self.assertIn('total: 0/1 commands match', output)
                    if limit:
                        self.assertIn('"results": null', output)
                        self.assertIn('"results": [[true, 1]]', output)

    def test_report_keeps_raw_callbacks_for_valid_and_null_inputs(self):
        valid = CommandComparisonTests.record(1)
        for rust, mismatch in ((valid, False), ({**valid, 'results': None}, True)):
            with self.subTest(rust=rust), tempfile.TemporaryDirectory() as tmp:
                build = Path(tmp)
                self.run_report(build, valid, rust, 'positive_result',
                                expect_mismatch=mismatch, allow_gaps=mismatch)
                report = json.loads((build / 'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['mismatches'], int(mismatch))
                self.assertEqual(report['comparison_overrides'][0]['vanilla_results'], valid['results'])
                self.assertEqual(report['comparison_overrides'][0]['rust_results'], rust['results'])


class HelpUsageComparisonTests(unittest.TestCase):
    PLAIN = [None] + [False] * 5

    def usage(self, *rules, cmd='/help'):
        return {'cmd': cmd, 'messages': [[['/gamerule (' + '|'.join(rules) + ')', self.PLAIN]]],
                'results': [[True, 1]]}

    def test_rule_identities_are_unordered_but_alias_registration_is_not(self):
        left = self.usage('a', 'minecraft:a', 'b', 'minecraft:b')
        right = self.usage('b', 'minecraft:b', 'a', 'minecraft:a')
        originals = copy.deepcopy((left, right))
        self.assertIsNone(compare(left, right))
        self.assertEqual((left, right), originals)
        for alternatives in [
                ('minecraft:a', 'a', 'b', 'minecraft:b'),
                ('a', 'b', 'minecraft:a', 'minecraft:b'),
                ('a', 'minecraft:a'),
                ('a', 'minecraft:a', 'a', 'minecraft:a'),
                ('a', 'minecraft:a', 'c', 'minecraft:c')]:
            self.assertEqual(compare(left, self.usage(*alternatives)), 'messages')

    def test_rule_order_normalization_does_not_mask_chat_styles_or_callbacks(self):
        left = self.usage('a', 'minecraft:a', 'b', 'minecraft:b')
        right = self.usage('b', 'minecraft:b', 'a', 'minecraft:a')
        self.assertEqual(compare({**left, 'cmd': '/say text'}, {**right, 'cmd': '/say text'}), 'messages')
        styled = copy.deepcopy(right)
        styled['messages'][0][0][1] = [123] + [False] * 5
        self.assertEqual(compare(left, styled), 'messages')
        self.assertEqual(compare(left, {**right, 'results': [[True, 2]]}), 'results')

    def root_usage(self, *lines):
        return {'cmd': '/help', 'messages': [[[line, self.PLAIN]] for line in lines],
                'results': [[True, len(lines)]]}

    def test_native_extension_projection_is_explicit_and_leaves_raw_records_intact(self):
        vanilla = self.root_usage('/help [<command>]', '/say <message>')
        native = self.root_usage('/help [<command>]', '/say <message>', '/modprofile (start|stop|report)')
        originals = copy.deepcopy((vanilla, native))
        self.assertEqual(compare(vanilla, native), 'messages')
        self.assertIsNone(compare(vanilla, native, 'vanilla_help'))
        self.assertEqual((vanilla, native), originals)
        # The expected vanilla data is never projected.
        self.assertEqual(compare(native, native, 'vanilla_help'), 'messages')

    def test_projection_retains_unknown_roots_vanilla_order_styles_and_state(self):
        vanilla = self.root_usage('/help [<command>]', '/say <message>')
        for lines in [
                ('/help [<command>]', '/say <message>', '/unknown_extension'),
                ('/help [<command>]', '/modprofile (start|stop|report)'),
                ('/say <message>', '/help [<command>]', '/modprofile (start|stop|report)')]:
            self.assertEqual(compare(vanilla, self.root_usage(*lines), 'vanilla_help'), 'messages')
        native = self.root_usage('/help [<command>]', '/say <message>', '/modprofile (start|stop|report)')
        styled = copy.deepcopy(native)
        styled['messages'][0][0][1] = [123] + [False] * 5
        self.assertEqual(compare(vanilla, styled, 'vanilla_help'), 'messages')
        self.assertEqual(compare(vanilla, {**native, 'state': 1}, 'vanilla_help'), 'state')

    def test_projection_cannot_repair_wrong_failed_or_malformed_raw_usage_counts(self):
        vanilla = self.root_usage('/help [<command>]')
        native = self.root_usage('/help [<command>]', '/modprofile (start|stop|report)')
        for results in ([[True, 1]], [[True, 3]], [[False, 2]], [[True, True]],
                        [[True, 2.0]], [[True, 2], [True, 2]], []):
            self.assertEqual(compare(vanilla, {**native, 'results': results}, 'vanilla_help'), 'vanilla_help')
        duplicate = self.root_usage('/help [<command>]', '/modprofile start', '/modprofile stop')
        self.assertEqual(compare(vanilla, duplicate, 'vanilla_help'), 'vanilla_help')
        self.assertEqual(compare({**vanilla, 'cmd': '/help execute'}, native, 'vanilla_help'), 'vanilla_help')


class UnorderedAttributesTests(unittest.TestCase):
    KEY, PLAIN, ID = [5636095] + [False] * 5, [None] + [False] * 5, [5635925] + [False] * 5

    def body(self, *entries):
        """`/data get entity` feedback holding an `attributes` list of (id, base) entries, as the printer styles it."""
        spans = [['Pig has the following entity data: {', self.PLAIN], ['attributes', self.KEY], [': [', self.PLAIN]]
        for n, (name, base) in enumerate(entries):
            spans += [['{' if n == 0 else ', {', self.PLAIN], ['id', self.KEY], [': "', self.PLAIN],
                      [f'minecraft:{name}', self.ID], ['", ', self.PLAIN], ['base', self.KEY], [': ' + base, self.PLAIN],
                      ['}', self.PLAIN]]
        spans += [[']}', self.PLAIN]]
        return {'cmd': '/data get entity x', 'messages': [spans], 'results': [[True, 1]]}

    def test_the_lists_order_is_ignored_and_its_entries_are_not(self):
        speed_first = self.body(('movement_speed', '0.25d'), ('max_health', '20.0d'))
        health_first = self.body(('max_health', '20.0d'), ('movement_speed', '0.25d'))
        other_base = self.body(('max_health', '10.0d'), ('movement_speed', '0.25d'))
        self.assertNotEqual(speed_first, health_first)
        self.assertEqual(unordered_attributes(speed_first), unordered_attributes(health_first))
        self.assertNotEqual(unordered_attributes(other_base), unordered_attributes(health_first))
        plain = {'cmd': '/say', 'messages': [[['attributes', self.PLAIN]]], 'results': [[True, 1]]}
        self.assertEqual(unordered_attributes(plain), plain)

    def raw_body(self, body):
        return {'cmd': '/data get entity x',
                'messages': [[['Pig has the following entity data: ' + body, self.PLAIN]]],
                'results': [[True, 1]]}

    def test_only_the_root_entity_attribute_list_is_unordered(self):
        for body in ('{CustomName: "attributes: [{id: b}, {id: a}]"}',
                     "{CustomName: 'attributes: [{id: b}, {id: a}]'}",
                     '{otherattributes: [{id: b}, {id: a}]}',
                     '{custom: {attributes: [{id: b}, {id: a}]}}'):
            with self.subTest(body=body):
                record = self.raw_body(body)
                other = self.raw_body(body.replace('{id: b}, {id: a}', '{id: a}, {id: b}'))
                self.assertEqual(unordered_attributes(record), record)
                self.assertNotEqual(unordered_attributes(record), unordered_attributes(other))
        record = self.raw_body('{attributes: [{id: b}, {id: a}]}')
        record['cmd'] = '/say attributes'
        self.assertEqual(unordered_attributes(record), record)

    def test_entries_duplicates_modifiers_and_other_state_stay_significant(self):
        first = '{id: "minecraft:max_health", base: 20.0d, modifiers: [{id: "x", amount: 1.0d}, {id: "y", amount: 2.0d}]}'
        second = '{id: "minecraft:movement_speed", base: 0.25d}'
        body = '{attributes: [' + first + ', ' + second + ', ' + first + '], Motion: [1.0d, 2.0d, 3.0d], invulnerable_time: 30}'
        record = self.raw_body(body)
        original = copy.deepcopy(record)
        reordered = self.raw_body(body.replace(first + ', ' + second + ', ' + first,
                                               second + ', ' + first + ', ' + first))
        self.assertEqual(unordered_attributes(record), unordered_attributes(reordered))
        for changed in (body.replace(', ' + first + '], Motion', '], Motion'),
                        body.replace('amount: 1.0d', 'amount: 3.0d'),
                        body.replace('id: "x"', 'id: "z"'),
                        body.replace('{id: "x", amount: 1.0d}, {id: "y", amount: 2.0d}',
                                     '{id: "y", amount: 2.0d}, {id: "x", amount: 1.0d}'),
                        body.replace('[1.0d, 2.0d, 3.0d]', '[2.0d, 1.0d, 3.0d]'),
                        body.replace('invulnerable_time: 30', 'invulnerable_time: 29')):
            with self.subTest(body=changed):
                self.assertNotEqual(unordered_attributes(record), unordered_attributes(self.raw_body(changed)))
        self.assertEqual(record, original)
        for field, value in (('results', [[False, 0]]), ('state', {'health': 19})):
            changed = {**record, field: value}
            self.assertNotEqual(unordered_attributes(record), unordered_attributes(changed))

    def test_quotes_nested_lists_and_malformed_input(self):
        first = r'''{id: "b", note: 'comma, bracket ] and "quote"', nested: [1, 2]}'''
        second = r'''{id: "a", note: "escaped \" and comma, bracket ]"}'''
        left = self.raw_body('{attributes: [' + first + ', ' + second + ']}')
        right = self.raw_body('{attributes: [' + second + ', ' + first + ']}')
        self.assertEqual(unordered_attributes(left), unordered_attributes(right))
        for body in ('{attributes: [{id: b}, {id: a}',
                     '{attributes: [{id: b}, {id: a}}]}',
                     '{attributes: [{id: b}, {id: a}], CustomName: "unterminated}'):
            with self.subTest(body=body):
                record = self.raw_body(body)
                self.assertEqual(unordered_attributes(record), record)

    def test_styles_of_entries_and_all_separators_are_retained(self):
        record = self.body(('movement_speed', '0.25d'), ('max_health', '20.0d'), ('max_health', '20.0d'))
        normalized = unordered_attributes(record)
        styled = copy.deepcopy(record)
        styled['messages'][0][4][1] = [123] + [False] * 5
        self.assertNotEqual(unordered_attributes(styled), normalized)
        # The second separator's style must not be replaced by a copy of the first.
        styled = copy.deepcopy(record)
        styled['messages'][0][19] = [', ', [123] + [False] * 5]
        styled['messages'][0].insert(20, ['{', self.PLAIN])
        self.assertNotEqual(unordered_attributes(styled), normalized)
