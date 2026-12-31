"""A data pack's `minecraft:damage_protection` enchantments on what a mob wears and holds."""

import json

GROUP = 'mob damage protection'

_COST = {'base': 1, 'per_level_above_first': 0}


def _enchantment(slot, *effects):
    return {'description': 'Mob protection', 'supported_items': '#minecraft:enchantable/armor', 'weight': 1,
            'max_level': 20, 'min_cost': _COST, 'max_cost': _COST, 'anvil_cost': 1, 'slots': [slot],
            'effects': {'minecraft:damage_protection': [
                {'effect': effect, **({'requirements': requirements} if requirements else {})}
                for effect, requirements in effects]}}


def _add(value):
    return {'type': 'minecraft:add', 'value': value}


def _entity(entity, kind):
    return {'type': 'minecraft:entity_properties', 'entity': entity,
            'predicate': {'minecraft:entity_type': f'minecraft:{kind}'}}


def _above(y):
    return {'type': 'minecraft:location_check', 'predicate': {'position': {'y': {'min': y}}}}


_FIRE = {'type': 'minecraft:damage_source_properties', 'predicate': {
    'tags': [{'expected': True, 'id': '#minecraft:is_fire'}]}}
_GROUNDED = {'type': 'minecraft:entity_properties', 'entity': 'this',
             'predicate': {'minecraft:flags': {'is_flying': False}}}
_BY_ARROW = {'type': 'minecraft:damage_source_properties', 'predicate': {
    'direct_entity': {'minecraft:entity_type': 'minecraft:arrow'}}}
_MULTIPLY = {'type': 'minecraft:multiply', 'factor': 3}

ENCHANTMENTS = {
    'guard': _enchantment('armor', (
        _add({'type': 'minecraft:linear', 'base': 10, 'per_level_above_first': 1}), None)),
    'chain': _enchantment('armor', ({'type': 'minecraft:all_of', 'effects': [_add(4), _MULTIPLY]}, None)),
    'four': _enchantment('armor', (_add(4), None)),
    'triple': _enchantment('armor', (_MULTIPLY, None)),
    'weaken': _enchantment('armor', (_add(-10), None)),
    'fire': _enchantment('armor', (_add(10), _FIRE)),
    'boots': _enchantment('feet', (_add(10), None)),
    'held': _enchantment('mainhand', (_add(10), None)),
    'zombie': _enchantment('armor', (_add(10), _entity('this', 'zombie'))),
    'husk': _enchantment('armor', (_add(10), _entity('this', 'husk'))),
    'player_hit': _enchantment('armor', (_add(10), _entity('attacker', 'player'))),
    'high': _enchantment('armor', (_add(10), _above(200))),
    'higher': _enchantment('armor', (_add(10), _above(210))),
    'always': _enchantment('armor', (_add(10), {'type': 'minecraft:random_chance', 'chance': 1})),
    'grounded': _enchantment('armor', (_add(10), _GROUNDED)),
    'not_grounded': _enchantment('armor', (_add(10), {'type': 'minecraft:inverted', 'term': _GROUNDED})),
    'by_arrow': _enchantment('armor', (_add(10), _BY_ARROW)),
    'not_by_arrow': _enchantment('armor', (_add(10), {'type': 'minecraft:inverted', 'term': _BY_ARROW})),
    'never': _enchantment('armor', (_add(10), {'type': 'minecraft:random_chance', 'chance': 0})),
}


def install(world):
    root = world / 'datapacks/command-selector-fixture/data/mob_protection/enchantment'
    root.mkdir(parents=True, exist_ok=True)
    for name, enchantment in ENCHANTMENTS.items():
        (root / f'{name}.json').write_text(json.dumps(enchantment), encoding='utf-8')


def _worn(slot, enchantments, item):
    levels = ','.join(f'"{name if ":" in name else "mob_protection:" + name}":{level}'
                      for name, level in enchantments.items())
    return f'{slot}:{{id:"minecraft:{item}",components:{{"minecraft:enchantments":{{{levels}}}}}}}'


def cases(cmd, setup):
    """`LivingEntity.getDamageAfterMagicAbsorb` takes 4% per point of `EnchantmentHelper.getDamageProtection`, up to
    20 points, off 10 damage that skips the armor of a mob with 20 health.
    A husk, because a zombie burns in daylight."""
    chest = 'leather_chestplate'
    arrow = '@e[type=minecraft:arrow,tag=shot,limit=1]'
    ops = [cmd('/summon minecraft:arrow 2.5 230 2.5 {Tags:["shot"],NoGravity:1b}', expect_result=1)]
    for kind, equipment, damage, health in (
            # The level, the cap, a value effect of several, and pieces that share one value from the feet up.
            ('husk', [('chest', {}, chest)], 'generic', 1000),
            ('husk', [('chest', {'guard': 1}, chest)], 'generic', 1400),
            ('husk', [('chest', {'guard': 3}, chest)], 'generic', 1480),
            ('husk', [('chest', {'guard': 20}, chest)], 'generic', 1800),
            ('husk', [('chest', {'weaken': 1}, chest)], 'generic', 1000),
            ('husk', [('chest', {'chain': 1}, chest)], 'generic', 1480),
            ('husk', [('feet', {'four': 1}, 'leather_boots'), ('chest', {'triple': 1}, chest)], 'generic', 1480),
            ('husk', [('feet', {'triple': 1}, 'leather_boots'), ('chest', {'four': 1}, chest)], 'generic', 1159),
            # Protection skips what bypasses invulnerability; an enchantment that doesn't ask, doesn't.
            ('husk', [('chest', {'minecraft:protection': 4}, chest)], 'generic', 1159),
            ('husk', [('chest', {'minecraft:protection': 4, 'four': 1}, chest)], 'generic', 1319),
            ('husk', [('chest', {'minecraft:protection': 4}, chest)], 'out_of_world', 1000),
            ('husk', [('chest', {'guard': 1}, chest)], 'out_of_world', 1400),
            ('husk', [('chest', {'guard': 1}, chest)], 'sonic_boom', 1000),
            ('husk', [('chest', {'guard': 1}, chest)], 'starve', 1000),
            # Its slots.
            ('husk', [('feet', {'boots': 1}, 'leather_boots')], 'generic', 1400),
            ('husk', [('chest', {'boots': 1}, chest)], 'generic', 1000),
            ('husk', [('mainhand', {'held': 1}, 'stick')], 'generic', 1400),
            ('husk', [('mainhand', {'guard': 1}, 'stick')], 'generic', 1000),
            ('horse', [('body', {'guard': 1}, 'leather_horse_armor')], 'generic', 1400),
            ('horse', [('body', {'minecraft:protection': 4}, 'leather_horse_armor')], 'generic', 1159),
            # Its requirements.
            ('husk', [('chest', {'fire': 1}, chest)], 'on_fire', 1400),
            ('husk', [('chest', {'fire': 1}, chest)], 'generic', 1000),
            ('husk', [('chest', {'husk': 1}, chest)], 'generic', 1400),
            ('husk', [('chest', {'zombie': 1}, chest)], 'generic', 1000),
            ('husk', [('chest', {'player_hit': 1}, chest)], 'magic by @s', 1400),
            ('husk', [('chest', {'player_hit': 1}, chest)], 'magic', 1000),
            ('husk', [('chest', {'high': 1}, chest)], 'generic', 1400),
            ('husk', [('chest', {'higher': 1}, chest)], 'generic', 1000),
            ('husk', [('chest', {'grounded': 1}, chest)], 'generic', 1400),
            ('husk', [('chest', {'not_grounded': 1}, chest)], 'generic', 1000),
            ('husk', [('chest', {'by_arrow': 1}, chest)], f'generic by {arrow}', 1400),
            ('husk', [('chest', {'not_by_arrow': 1}, chest)], f'generic by {arrow}', 1000),
            ('husk', [('chest', {'not_by_arrow': 1}, chest)], 'generic', 1400),
            ('husk', [('chest', {'always': 1}, chest)], 'generic', 1400),
            ('husk', [('chest', {'never': 1}, chest)], 'generic', 1000)):
        target = f'@e[type=minecraft:{kind},tag=probe,limit=1]'
        ops += [cmd(f'/summon minecraft:{kind} 6.5 205 6.5 {{Tags:["probe"],NoAI:1b,NoGravity:1b,Health:20f,'
                    'attributes:[{id:"minecraft:max_health",base:20}],'
                    f'equipment:{{{",".join(_worn(*worn) for worn in equipment)}}}}}', expect_result=1),
                {'op': 'tick', 'n': 2},
                cmd(f'/damage {target} 10 minecraft:{damage}'),
                cmd(f'/data get entity {target} Health 100', expect_result=health),
                *setup(f'/tp {target} 6 -400 6', f'/kill {target}')]
    return [*ops, *setup(f'/kill {arrow}')]
