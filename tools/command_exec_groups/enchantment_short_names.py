"""A data pack's enchantments whose effects leave `minecraft:` out of the names."""

import json

GROUP = 'enchantment short names'

_COST = {'base': 1, 'per_level_above_first': 0}


def _enchantment(items, slot, effects):
    return {'description': 'Short names', 'supported_items': items, 'weight': 1, 'max_level': 1,
            'min_cost': _COST, 'max_cost': _COST, 'anvil_cost': 1, 'slots': [slot], 'effects': effects}


def _damage_source(tag):
    return {'type': 'damage_source_properties', 'predicate': {'tags': [{'expected': True, 'id': tag}]}}


ENCHANTMENTS = {
    'guard': _enchantment('#enchantable/armor', 'armor', {'damage_protection': [
        {'effect': {'type': 'add', 'value': {'type': 'linear', 'base': 10, 'per_level_above_first': 1}},
         'requirements': _damage_source('#is_fall')}]}),
    'chain': _enchantment('#enchantable/armor', 'armor', {'damage_protection': [
        {'effect': {'type': 'all_of', 'effects': [{'type': 'add', 'value': 4}, {'type': 'multiply', 'factor': 3}]},
         'requirements': {'type': 'any_of', 'terms': [{'type': 'random_chance', 'chance': 1}]}}]}),
    'player_guard': _enchantment('#enchantable/armor', 'armor', {'damage_protection': [
        {'effect': {'type': 'add', 'value': 10}, 'requirements': {
            'type': 'entity_properties', 'entity': 'this', 'predicate': {'entity_type': 'player'}}}]}),
    'husk_guard': _enchantment('#enchantable/armor', 'armor', {'damage_protection': [
        {'effect': {'type': 'add', 'value': 10}, 'requirements': {
            'type': 'entity_properties', 'entity': 'this', 'predicate': {'entity_type': 'husk'}}}]}),
    'fireproof': _enchantment('#enchantable/armor', 'armor', {'damage_immunity': [
        {'effect': {}, 'requirements': _damage_source('#is_fire')}]}),
    'strong': _enchantment('#enchantable/armor', 'armor', {'attributes': [
        {'id': 'strong', 'attribute': 'max_health', 'amount': 6, 'operation': 'add_value'}]}),
    'vanishing': _enchantment('#enchantable/armor', 'armor', {'prevent_equipment_drop': {}}),
    'spoils': _enchantment('stick', 'mainhand', {'equipment_drops': [
        {'enchanted': 'attacker', 'effect': {'type': 'add', 'value': 1}}]}),
    'volley': _enchantment('crossbow', 'hand', {
        'crossbow_charge_time': {'type': 'set', 'value': 0.125},
        'projectile_count': [{'effect': {'type': 'set', 'value': 4}}]}),
}


def install(world):
    root = world / 'datapacks/command-selector-fixture/data/short_names/enchantment'
    root.mkdir(parents=True, exist_ok=True)
    for name, enchantment in ENCHANTMENTS.items():
        (root / f'{name}.json').write_text(json.dumps(enchantment), encoding='utf-8')


def cases(cmd, setup):
    """`Identifier.parse` reads the names of effect components, effects, requirements, number providers, attributes,
    entity types and tags, so each may leave the namespace out."""
    ops = []
    for name, damage, health in (
            ('fireproof', 'in_fire', 2000), ('fireproof', 'generic', 1000), ('strong', 'generic', 1000)):
        target = '@e[type=minecraft:zombie,tag=probe,limit=1]'
        ops += [cmd(f'/summon minecraft:zombie 6.5 205 6.5 {{Tags:["probe"],NoAI:1b,NoGravity:1b,equipment:{{chest:'
                    f'{{id:"minecraft:leather_chestplate",components:{{enchantments:{{"short_names:{name}":1}}}}}}}}}}',
                    expect_result=1),
                {'op': 'tick', 'n': 2},
                cmd(f'/attribute {target} minecraft:max_health get', expect_result=26 if name == 'strong' else 20),
                cmd(f'/damage {target} 10 minecraft:{damage}'),
                cmd(f'/data get entity {target} Health 100', expect_result=health),
                *setup(f'/tp {target} 6 -400 6', f'/kill {target}')]
    # `prevent_equipment_drop` holds a certain drop back; the killer's `equipment_drops` makes an unlikely one certain.
    ops += setup('/gamerule mob_drops true')
    for name, chance, weapon, test in (
            ('guard', '2', 'stick', 'if'), ('vanishing', '2', 'stick', 'unless'), ('guard', '0.000001', 'stick', 'unless'),
            ('guard', '0.000001', 'stick[enchantments={"short_names:spoils":1}]', 'if')):
        ops += [*setup(f'/item replace entity @s weapon.mainhand with minecraft:{weapon}'),
                cmd('/summon minecraft:zombie 6.5 205 6.5 {Tags:["probe"],NoAI:1b,NoGravity:1b,drop_chances:{chest:'
                    f'{chance}f}},equipment:{{chest:{{id:"minecraft:leather_chestplate",components:{{enchantments:'
                    f'{{"short_names:{name}":1}}}}}}}}}}', expect_result=1),
                {'op': 'tick', 'n': 2},
                cmd('/damage @e[type=minecraft:zombie,tag=probe,limit=1] 1000 minecraft:player_attack by @s'),
                {'op': 'tick', 'n': 1},
                cmd(f'/execute {test} entity @e[type=minecraft:item,x=6.5,y=205,z=6.5,distance=..4,'
                    'nbt={Item:{id:"minecraft:leather_chestplate"}}]', expect_result=1),
                *setup('/kill @e[type=minecraft:item]', '/kill @e[type=minecraft:experience_orb]')]
    # A mob's armor only counts the vanilla protection enchantments in Horizon, so the player wears these.
    ops += setup('/gamerule mob_drops false', '/gamemode survival @s', '/gamerule natural_health_regeneration false')
    for name, damage, health in (
            ('guard', 'fall', 1400), ('guard', 'generic', 1000), ('chain', 'generic', 1480),
            ('player_guard', 'generic', 1400), ('husk_guard', 'generic', 1000)):
        ops += [*setup('/item replace entity @s armor.chest with minecraft:leather_chestplate'
                       f'[enchantments={{"short_names:{name}":1}}]', '/effect give @s minecraft:instant_health 1 9'),
                {'op': 'player_loop', 'label': f'{name} against {damage}', 'n': 25},
                cmd('/data get entity @s Health 100', expect_result=2000),
                cmd(f'/damage @s 10 minecraft:{damage}'),
                cmd('/data get entity @s Health 100', expect_result=health)]
    ops += setup('/effect give @s minecraft:instant_health 1 9')
    ops += setup('/clear @s', '/gamemode survival @s',
                 '/item replace entity @s weapon.mainhand with minecraft:crossbow'
                 '[enchantments={"short_names:volley":1}]',
                 '/give @s minecraft:arrow 8')
    ops += [{'op': 'use_item'}, {'op': 'player_loop', 'label': 'a short volley', 'n': 3},
            cmd('/data get entity @s SelectedItem.components."minecraft:charged_projectiles"', expect_result=4),
            {'op': 'release_item'}]
    return ops + setup('/clear @s', '/gamemode creative @s', '/gamerule natural_health_regeneration true')
