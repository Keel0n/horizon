"""Whose equipment and position a data pack's `minecraft:equipment_drops` enchantments read."""

import json

GROUP = 'equipment drop attacker'

_COST = {'base': 1, 'per_level_above_first': 0}


def _enchantment(enchanted, requirements=None):
    """Makes any drop certain."""
    effect = {'effect': {'type': 'minecraft:add', 'value': 5}, 'enchanted': enchanted}
    if requirements:
        effect['requirements'] = requirements
    return {'description': 'Drops', 'supported_items': '#minecraft:enchantable/weapon', 'weight': 1, 'max_level': 1,
            'min_cost': _COST, 'max_cost': _COST, 'anvil_cost': 1, 'slots': ['mainhand'],
            'effects': {'minecraft:equipment_drops': [effect]}}


def _entity(entity, kind):
    return {'type': 'minecraft:entity_properties', 'entity': entity,
            'predicate': {'minecraft:entity_type': f'minecraft:{kind}'}}


def _location(predicate):
    return {'type': 'minecraft:location_check', 'predicate': predicate}


ENCHANTMENTS = {
    'attacker': _enchantment('attacker'),
    'victim': _enchantment('victim'),
    'this_player': _enchantment('attacker', _entity('this', 'player')),
    'this_husk': _enchantment('attacker', _entity('this', 'husk')),
    'by_player': _enchantment('attacker', _entity('attacker', 'player')),
    # The husk dies at y 205, the player hits it from y 230.
    'above': _enchantment('attacker', _location({'position': {'y': {'min': 220}}})),
    'below': _enchantment('attacker', _location({'position': {'y': {'max': 220}}})),
    'in_web': _enchantment('attacker', _location({'block': {'blocks': 'minecraft:cobweb'}})),
    'in_vine': _enchantment('attacker', _location({'block': {'blocks': 'minecraft:vine'}})),
}


def install(world):
    root = world / 'datapacks/command-selector-fixture/data/equipment_drops/enchantment'
    root.mkdir(parents=True, exist_ok=True)
    for name, enchantment in ENCHANTMENTS.items():
        (root / f'{name}.json').write_text(json.dumps(enchantment), encoding='utf-8')


def _levels(name):
    return f'{{"equipment_drops:{name}":1}}' if name else '{}'


def cases(cmd, setup):
    """`Mob.dropCustomDeathLoot` gives `EnchantmentHelper.processEquipmentDropChance` the attacker as its entity: the
    enchantments on what the attacker holds count, also those for a victim, and `this` and the place are the
    attacker's. A husk, because a zombie burns in daylight."""
    husk = '@e[type=minecraft:husk,tag=probe,limit=1]'
    ops = setup('/scoreboard objectives add probe dummy', '/gamerule mob_drops true', '/tp @s 8.5 230 8.5 0 0',
                '/setblock 8 230 8 minecraft:cobweb')
    for held, worn, killer, dropped in (
            ('', '', '@s', 0), ('attacker', '', '@s', 1), ('', 'attacker', '@s', 0),
            ('victim', '', '@s', 1), ('', 'victim', '@s', 0),
            ('this_player', '', '@s', 1), ('this_husk', '', '@s', 0), ('by_player', '', '@s', 1),
            ('above', '', '@s', 1), ('below', '', '@s', 0), ('in_web', '', '@s', 1), ('in_vine', '', '@s', 0),
            ('attacker', '', None, 0), ('', 'victim', None, 0)):
        ops += [*setup(f'/item replace entity @s weapon.mainhand with minecraft:stick[enchantments={_levels(held)}]'),
                # Not an item with durability: that sometimes drops worn out, which leaves nothing.
                cmd('/summon minecraft:husk 6.5 205 6.5 {Tags:["probe"],NoAI:1b,NoGravity:1b,equipment:{mainhand:'
                    f'{{id:"minecraft:diamond",components:{{"minecraft:enchantments":{_levels(worn)}}}}}}},'
                    'drop_chances:{mainhand:0.0001f}}', expect_result=1),
                # A drop needs a player's hit in the last five seconds.
                cmd(f'/damage {husk} 1 minecraft:player_attack by @s'),
                cmd(f'/damage {husk} 100 minecraft:' + (f'player_attack by {killer}' if killer else 'generic')),
                {'op': 'tick', 'n': 1},
                cmd('/execute store result score drops probe if entity '
                    '@e[type=minecraft:item,nbt={Item:{id:"minecraft:diamond"}}]'),
                cmd('/scoreboard players get drops probe', expect_result=dropped),
                *setup('/kill @e[type=minecraft:husk,tag=probe]', '/kill @e[type=minecraft:item]')]
    return ops + setup('/setblock 8 230 8 minecraft:air', '/scoreboard objectives remove probe',
                       '/gamerule mob_drops false', '/clear @s')
