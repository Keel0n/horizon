"""Validate explicit tables against the command's available loot parameters."""

import json

GROUP = 'loot command context'
PREDICATES = {
    'loot_check:off': {'type': 'minecraft:killed_by_player'},
    'loot_check:on': {'type': 'minecraft:survives_explosion'},
}
LOOT_TABLES = {
    'loot_check:empty': {'pools': []},
    # Empty in vanilla; data packs fill it.
    'minecraft:entities/player': {'type': 'minecraft:entity', 'pools': [{
        'rolls': 1,
        'condition': {'type': 'minecraft:all_of', 'terms': [
            {'type': 'minecraft:killed_by_player'},
            {'type': 'minecraft:entity_properties', 'entity': 'this',
             'predicate': {'minecraft:entity_type': 'minecraft:player'}}]},
        'entries': [{'type': 'minecraft:item', 'name': 'minecraft:emerald'}]}]},
}


def install(world):
    root = world / 'datapacks/command-selector-fixture/data/loot_check'
    for path, data in {
        'tags/predicate/mixed.json': {'values': list(PREDICATES)},
        'item_modifier/count.json': {'type': 'minecraft:set_count', 'count': 1},
        'item_modifier/tool_bonus.json': {'type': 'minecraft:apply_bonus',
                                          'enchantment': 'minecraft:fortune', 'formula': 'minecraft:ore_drops'},
        'tags/item_modifier/mixed.json': {'values': ['loot_check:count', 'loot_check:tool_bonus']},
    }.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data), encoding='utf-8')


def cases(cmd, setup):
    item = '{type:"minecraft:item",name:"minecraft:stick"}'
    nested_pig = '{type:"minecraft:loot_table",value:"minecraft:entities/pig"}'
    simple = '{type:"minecraft:entity",pools:[{rolls:1,entries:[' + item + ']}]}'
    nested = '{pools:[{rolls:1,entries:[' + nested_pig + ']}]}'
    guarded = ('{pools:[{rolls:1,condition:{type:"minecraft:killed_by_player"},'
               'entries:[' + nested_pig + ']}]}')
    guarded_entry = ('{pools:[{rolls:1,entries:[{type:"minecraft:item",name:"minecraft:stick",'
                     'condition:{type:"minecraft:killed_by_player"},modifier:{'
                     'type:"minecraft:apply_bonus",enchantment:"minecraft:fortune",'
                     'formula:"minecraft:ore_drops"}}]}]}')
    compact_and = ('{pools:[{rolls:0,condition:{type:"minecraft:all_of",'
                   'terms:{type:"minecraft:killed_by_player"}},entries:[' + nested_pig + ']}]}')
    compact_or = ('{pools:[{rolls:0,condition:{type:"minecraft:any_of",'
                  'terms:{type:"minecraft:survives_explosion"}},entries:[' + nested_pig + ']}]}')
    enchantments = ('{type:"minecraft:set_enchantments",enchantments:{"minecraft:sharpness":'
                    '{type:"minecraft:from_float",input:{type:"minecraft:enchantment_level",amount:1.0}}}}')
    copy_data = ('{type:"minecraft:copy_custom_data",source:"block_entity",'
                 'ops:[{source:"x",target:"x",op:"replace"}]}')
    level_provider = '{type:"minecraft:enchantment_level",amount:1.0}'
    bound_condition = ('{type:"minecraft:float_value_check",value:0.0,test:{min:' + level_provider + '}}')
    tagged_modifier = '{pools:[],modifier:{type:"minecraft:sequence",functions:"#loot_check:mixed"}}'
    shared = '{type:"minecraft:loot_table",value:"loot_check:empty"}'

    def tagged_predicate(kind):
        return ('{pools:[{rolls:0,condition:{type:"minecraft:' + kind + '",terms:"#loot_check:mixed"},'
                'entries:[' + nested_pig + ']}]}')

    return [
        cmd('/loot give @s loot minecraft:entities/pig'),
        cmd('/loot give @s fish minecraft:entities/pig 3 220 3'),
        cmd(f'/loot give @s loot {nested}'),
        cmd(f'/loot give @s fish {nested} 3 220 3'),
        cmd(f'/loot give @s loot {simple}', expect_result=1),
        cmd(f'/loot give @s fish {simple} 3 220 3', expect_result=1),
        cmd(f'/loot give @s loot {guarded}', expect_result=0),
        cmd(f'/loot give @s loot {guarded_entry}'),
        cmd(f'/loot give @s loot {compact_and}', expect_result=0),
        cmd(f'/loot give @s loot {compact_or}'),
        cmd(f'/loot give @s loot {{pools:[],modifier:{enchantments}}}'),
        cmd(f'/loot give @s loot {{pools:[],modifier:{copy_data}}}'),
        *setup('/scoreboard objectives add loot_cb dummy', '/scoreboard players set #loot loot_cb 17'),
        cmd(f'/execute store result score #loot loot_cb run loot give @s loot {nested}'),
        cmd('/scoreboard players get #loot loot_cb', expect_result=17),
        *setup('/scoreboard players set #loot loot_cb 17'),
        cmd('/execute as @s store success score #loot loot_cb run loot give @s loot minecraft:entities/pig'),
        cmd('/scoreboard players get #loot loot_cb', expect_result=17),
        cmd(f'/loot give @s loot {{pools:[{{rolls:0,condition:{bound_condition},entries:[{item}]}}]}}'),
        cmd('/loot give @s loot {pools:[],modifier:{type:"minecraft:set_custom_model_data",'
            'floats:{mode:"replace_all",values:[' + level_provider + ']}}}'),
        cmd('/loot give @s loot {pools:[],modifier:{type:"minecraft:set_custom_model_data",'
            'colors:{mode:"replace_all",values:[{type:"minecraft:from_float",input:' + level_provider + '}]}}}'),
        cmd(f'/loot give @s loot {tagged_predicate("all_of")}', expect_result=0),
        cmd(f'/loot give @s loot {tagged_predicate("any_of")}'),
        cmd(f'/loot give @s loot {tagged_modifier}'),
        cmd(f'/loot give @s fish {tagged_modifier} 3 220 3', expect_result=0),
        cmd(f'/loot give @s loot {{pools:[{{rolls:0,entries:[{shared},{shared}]}}]}}', expect_result=0),
        # `Entity.getLootTable`: a mob's own table, which may not exist, else its type's.
        *setup('/summon pig 3.5 220 3.5 {NoAI:1b,Age:-100,Tags:["loot_kill_0"]}',
               '/summon pig 3.5 220 3.5 {NoAI:1b,DeathLootTable:"entities/sheep",Tags:["loot_kill_1"]}',
               '/summon pig 3.5 220 3.5 {NoAI:1b,DeathLootTable:"loot_check:gone",Tags:["loot_kill_2"]}'),
        *(cmd(f'/loot give @s kill @e[tag=loot_kill_{i},limit=1]') for i in range(3)),
        cmd('/loot give @s kill @s', expect_result=1),
        *setup('/kill @e[type=pig]', '/clear @s minecraft:emerald', '/clear @s minecraft:porkchop',
               '/clear @s minecraft:mutton'),
        *setup('/scoreboard objectives remove loot_cb', '/clear @s minecraft:stick'),
    ]
