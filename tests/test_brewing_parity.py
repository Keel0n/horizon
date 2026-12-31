import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.environment import patched_environment
from tools import test_brewing_parity as brewing


class BrewingCases(unittest.TestCase):
    def test_expanded_cases_cover_input_and_output_potions(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        recipes = root / 'data/minecraft/recipe/brewing'
        recipes.mkdir(parents=True)
        (root / 'items.json').write_text('{}')
        (recipes / 'healing.json').write_text(json.dumps({
            'type': 'minecraft:brewing',
            'input': {'item': 'minecraft:potion', 'potion_contents': {'potions': 'minecraft:healing'}},
            'reagent': {'item': 'minecraft:glowstone_dust'},
            'output': {'id': 'minecraft:potion', 'components': {
                'minecraft:potion_contents': {'potion': 'minecraft:strong_healing'}}},
        }))

        def cases(*flags):
            with patch.object(brewing.lab, 'RESOURCES', root), patched_environment(), \
                    patch.object(sys, 'argv', ['brewing', '--no-tick', *flags]):
                path, _ = brewing.make_cases(root)
                return path.read_text().splitlines()

        baseline = cases('--baseline')
        expanded = cases()
        reagent = '{id:"minecraft:glowstone_dust",count:1}'
        for potion in ('healing', 'strong_healing'):
            bottle = ('{id:"minecraft:splash_potion",count:1,components:{"minecraft:potion_contents":'
                      '{potion:"minecraft:%s"}}}' % potion)
            pair = f'{bottle} {reagent} {bottle}'
            self.assertNotIn(pair, baseline)
            self.assertIn(pair, expanded)
            self.assertIn(f'- - {bottle}', expanded)
