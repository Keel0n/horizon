"""The `player` family of tools/parity_fuzz.py: a player beside one block or entity, acting on it (#28338).

Each scenario is one of four kinds, through the player's own packets where the harness has them:

- `use`: an item used on a block, which works the block or places what is held;
- `break`: a block broken with a tool or a bare hand;
- `interact`: an item used on an entity;
- `menu`: a container opened, a few slots clicked, and closed.

A comparator reads the block from its east side. After the actions the scenario reads the states around the block, the
block entity, the comparator's output, the player's inventory and what dropped, at once and after a few ticks.
"""

TARGET, COMPARATOR = [7, 0, 7], [8, 0, 7]
# Where the player stands, and the yaw that faces the block. East is the comparator's.
STANDS = [([7.5, 0, 4.5], 0), ([7.5, 0, 10.5], 180), ([4.5, 0, 7.5], -90)]
UP, NORTH, SOUTH, WEST = 1, 2, 3, 4  # Direction.get3DDataValue; the faces a player there can see
FACE = {0: NORTH, 180: SOUTH, -90: WEST}
CURSORS = [[0.5, 1.0, 0.5], [0.2, 0.8, 0.0], [0.8, 0.2, 0.0], [0.5, 0.5, 0.5]]
SILK, FORTUNE = '[enchantments={"minecraft:silk_touch":1}]', '[enchantments={"minecraft:fortune":3}]'
WATER_BOTTLE = 'potion[potion_contents={potion:"minecraft:water"}]'
DYED_HELMET = 'leather_helmet[dyed_color=255]'

# A block -> the items that do something to it. A quarter of the uses take any item of the table instead.
USES = {
    'decorated_pot': ['stone', 'stick', 'diamond_sword', 'egg'],
    'decorated_pot{item:{id:"minecraft:stone",count:63}}': ['stone', 'stick'],
    'chiseled_bookshelf[facing=north]': ['book', 'enchanted_book', 'writable_book', 'stone'],
    'oak_shelf[facing=north]': ['stone', 'diamond_sword', 'egg'],
    'composter[level=0]': ['wheat_seeds', 'bread', 'cake', 'stone'],
    'composter[level=6]': ['wheat_seeds', 'pumpkin_pie'],
    'composter[level=8]': ['wheat_seeds', 'stone'],
    'cauldron': ['water_bucket', 'lava_bucket', 'powder_snow_bucket', WATER_BOTTLE, 'bucket'],
    'water_cauldron[level=1]': ['glass_bottle', WATER_BOTTLE, DYED_HELMET, 'bucket'],
    'water_cauldron[level=3]': ['bucket', 'glass_bottle', DYED_HELMET, 'red_shulker_box', 'lava_bucket'],
    'lava_cauldron': ['bucket', 'water_bucket', 'glass_bottle'],
    'powder_snow_cauldron[level=3]': ['bucket', 'glass_bottle'],
    'jukebox': ['music_disc_cat', 'music_disc_pigstep', 'stone'],
    'lectern[facing=north]': ['writable_book', 'written_book[written_book_content={title:"a",author:"b",pages:["c"]}]', 'stone'],
    'campfire[facing=north]': ['beef', 'potato', 'iron_shovel', 'stone'],
    'campfire[facing=north,lit=false]': ['flint_and_steel', 'fire_charge', 'beef'],
    'cake': ['candle', 'red_candle', 'stone'],
    'candle': ['candle', 'flint_and_steel', 'stone'],
    'candle[candles=4]': ['candle', 'fire_charge'],
    'candle_cake': ['flint_and_steel', 'stone'],
    'flower_pot': ['dandelion', 'oak_sapling', 'bamboo', 'stone'],
    'potted_dandelion': ['dandelion', 'stone'],
    'respawn_anchor': ['glowstone'],
    'beehive[facing=north,honey_level=5]': ['glass_bottle', 'shears', 'stone'],
    'bell': ['stone'], 'lever[face=floor]': ['stone'], 'stone_button[face=floor]': ['stone'],
    'oak_button[face=floor]': ['stone'], 'oak_trapdoor': ['stone'], 'iron_trapdoor': ['stone'],
    'oak_fence_gate': ['stone'], 'repeater': ['stone'], 'comparator': ['stone'], 'daylight_detector': ['stone'],
    'note_block': ['stone', 'skeleton_skull'], 'redstone_wire': ['stone'],
    'oak_sign': ['red_dye', 'glow_ink_sac', 'honeycomb'],
    'oak_sign{front_text:{messages:["a","","",""]}}': ['red_dye', 'glow_ink_sac', 'ink_sac', 'honeycomb'],
    'end_portal_frame': ['ender_eye'], 'end_portal_frame[eye=true]': ['ender_eye'],
    'tnt': ['flint_and_steel', 'fire_charge'], 'pumpkin': ['shears', 'stone'],
    'grass_block': ['iron_hoe', 'iron_shovel', 'bone_meal', WATER_BOTTLE],
    'dirt': ['iron_hoe', 'iron_shovel', WATER_BOTTLE], 'rooted_dirt': ['iron_hoe', 'iron_shovel'],
    'coarse_dirt': ['iron_hoe', 'iron_shovel'],
    'oak_log[axis=x]': ['iron_axe', 'stone'], 'copper_block': ['honeycomb', 'iron_axe'],
    'waxed_oxidized_copper': ['iron_axe'], 'exposed_copper': ['iron_axe', 'honeycomb'],
    'obsidian': ['end_crystal', 'flint_and_steel'], 'stone': ['flint_and_steel', 'fire_charge'],
    'spawner': ['pig_spawn_egg'], 'crafter': ['stone'], 'copper_golem_statue': ['iron_axe', 'honeycomb'],
}
# What is placed on a base block's face.
PLACED = ['oak_stairs', 'oak_slab', 'torch', 'redstone_torch', 'lantern', 'ladder', 'oak_door', 'iron_door', 'white_bed',
          'oak_sign', 'rail', 'powered_rail', 'repeater', 'comparator', 'lever', 'stone_button', 'observer', 'piston',
          'hopper', 'dispenser', 'chest', 'ender_chest', 'barrel', 'white_banner', 'skeleton_skull', 'candle', 'sea_pickle',
          'turtle_egg', 'redstone', 'vine', 'glow_lichen', 'scaffolding', 'cactus', 'sand', 'oak_fence', 'oak_fence_gate',
          'cobblestone_wall', 'iron_bars', 'glass_pane', 'oak_log', 'oak_leaves', 'tnt', 'lightning_rod', 'end_rod', 'bell',
          'grindstone', 'amethyst_cluster', 'pointed_dripstone', 'shulker_box', 'furnace', 'crafter', 'decorated_pot',
          'chiseled_bookshelf', 'oak_shelf', 'beehive', 'jukebox', 'anvil', 'loom', 'stonecutter', 'campfire', 'snow',
          'white_carpet', 'oak_trapdoor', 'dandelion', 'sunflower', 'oak_sapling', 'sugar_cane', 'bamboo', 'lily_pad',
          'calibrated_sculk_sensor', 'resin_clump', 'pale_hanging_moss', 'firefly_bush', 'leaf_litter', 'copper_chest',
          'shulker_box[container=[{slot:2,item:{id:"minecraft:stone",count:3}}]]', 'barrel[custom_name="fz"]',
          'armor_stand', 'item_frame', 'glow_item_frame']
BASES = ['stone', 'oak_slab', 'oak_slab[type=top]', 'grass_block', 'sand', 'glass', 'oak_fence', 'oak_leaves', 'snow',
         'oak_stairs', 'hopper', 'farmland', 'slime_block', 'cobblestone_wall']
ENTITY_ITEMS = {'armor_stand': 'armor_stand', 'item_frame': 'item_frame', 'glow_item_frame': 'glow_item_frame',
                'end_crystal': 'end_crystal'}

BROKEN = ['stone', 'dirt', 'grass_block', 'gravel', 'glass', 'oak_log', 'oak_leaves', 'coal_ore', 'diamond_ore',
          'redstone_ore', 'gold_ore', 'nether_gold_ore', 'glowstone', 'sea_lantern', 'bookshelf', 'clay', 'melon', 'cobweb',
          'ice', 'snow[layers=5]', 'snow_block', 'turtle_egg[eggs=3]', 'candle[candles=3]', 'sea_pickle[pickles=3]',
          'chest{Items:[{Slot:3b,id:"minecraft:stone",count:7}]}', 'decorated_pot{item:{id:"minecraft:egg",count:5}}',
          'shulker_box{Items:[{Slot:0b,id:"minecraft:stone",count:7}]}', 'ender_chest', 'campfire', 'beehive[honey_level=3]',
          'jukebox{RecordItem:{id:"minecraft:music_disc_cat",count:1}}', 'chiseled_bookshelf', 'flower_pot', 'potted_dandelion',
          'cake', 'redstone_wire', 'comparator', 'spawner', 'sculk', 'sculk_catalyst', 'infested_stone', 'suspicious_sand',
          'amethyst_cluster', 'large_amethyst_bud', 'oak_slab[type=double]', 'vine[south=true]', 'short_grass', 'tnt',
          'white_banner{patterns:[{pattern:"minecraft:cross",color:"red"}]}', 'player_head', 'barrel{CustomName:"fz"}',
          'brown_mushroom_block', 'mud', 'packed_ice', 'honey_block', 'creaking_heart', 'farmland', 'dirt_path', 'bedrock']
TOOLS = ['air', 'stick', 'wooden_pickaxe', 'iron_pickaxe', 'diamond_pickaxe' + SILK, 'diamond_pickaxe' + FORTUNE, 'iron_axe',
         'diamond_axe' + FORTUNE, 'iron_shovel', 'diamond_shovel' + SILK, 'shears', 'iron_sword', 'iron_hoe',
         'iron_pickaxe[damage=249]']

NAMED = 'name_tag[custom_name="fz"]'
# An entity -> (its NBT, the items to use on it).
INTERACT = {
    'sheep': ({}, ['shears', 'red_dye', 'wheat', 'white_dye']), 'cow': ({}, ['bucket', 'wheat']),
    'mooshroom': ({}, ['bowl', 'shears', 'bucket', 'wheat']), 'pig': ({}, ['carrot', 'saddle', 'pig_spawn_egg']),
    'chicken': ({}, ['wheat_seeds', 'chicken_spawn_egg']), 'goat': ({}, ['bucket', 'wheat']),
    'iron_golem': ({'Health': '20.0f'}, ['iron_ingot', 'stone']), 'snow_golem': ({}, ['shears']),
    'bogged': ({}, ['shears']), 'allay': ({}, ['stone', 'amethyst_shard']), 'axolotl': ({}, ['water_bucket', 'tropical_fish_bucket']),
    'bee': ({}, ['dandelion']), 'rabbit': ({}, ['carrot']), 'turtle': ({}, ['seagrass']), 'panda': ({}, ['bamboo']),
    'fox': ({}, ['sweet_berries']), 'cat': ({}, ['cod']), 'wolf': ({}, ['bone', 'beef']), 'parrot': ({}, ['wheat_seeds', 'cookie']),
    'frog': ({}, ['slime_ball']), 'tadpole': ({}, ['water_bucket', 'slime_ball']), 'cod': ({}, ['water_bucket']),
    'strider': ({}, ['warped_fungus', 'saddle']), 'hoglin': ({}, ['crimson_fungus']), 'sniffer': ({}, ['torchflower_seeds']),
    'armadillo': ({}, ['spider_eye', 'brush']), 'copper_golem': ({}, ['iron_axe', 'honeycomb', 'stone']),
    'zombie_villager': ({'active_effects': '[{id:"minecraft:weakness",duration:200}]'}, ['golden_apple']),
    'creeper': ({}, ['flint_and_steel']), 'villager': ({}, ['stone']), 'happy_ghast': ({}, ['white_harness', 'snowball']),
    'armor_stand': ({'ShowArms': '1b'}, ['iron_helmet', 'iron_boots', 'stone', 'shield', 'air']),
    'chest_minecart': ({}, ['stone']), 'hopper_minecart': ({}, ['stone']), 'furnace_minecart': ({}, ['coal', 'stone']),
}
# Mobs that are no `AgeableMob`: the tag of a baby is not theirs.
NEVER_YOUNG = {'iron_golem', 'snow_golem', 'bogged', 'allay', 'tadpole', 'cod', 'copper_golem', 'zombie_villager', 'creeper'}

# A menu's block -> how many slots come before the 36 of the player, and what may lie in them.
MENUS = {'chest': 27, 'barrel': 27, 'ender_chest': 27, 'shulker_box': 27, 'hopper': 5, 'dispenser': 9, 'dropper': 9,
         'furnace': 3, 'blast_furnace': 3, 'smoker': 3, 'brewing_stand': 5, 'crafting_table': 10, 'anvil': 3,
         'grindstone': 3, 'stonecutter': 2, 'smithing_table': 4, 'loom': 4, 'cartography_table': 3, 'crafter': 9,
         'enchanting_table': 2, 'beacon': 1}
HOLDS_ITEMS = {'chest', 'barrel', 'shulker_box', 'hopper', 'dispenser', 'dropper', 'furnace', 'blast_furnace', 'smoker',
               'brewing_stand', 'crafter'}
STACKS = [('stone', 64), ('stone', 7), ('egg', 16), ('egg', 3), ('iron_sword', 1), ('iron_sword[damage=100]', 1),
          ('iron_sword[enchantments={"minecraft:sharpness":2}]', 1), ('coal', 5), ('raw_iron', 9), ('oak_log', 12),
          ('oak_planks', 8), ('stick', 4), ('white_banner', 2), ('red_dye', 3), ('blaze_powder', 2), ('nether_wart', 3),
          (WATER_BOTTLE, 1), ('lapis_lazuli', 5), ('book', 2), ('shulker_box', 1), ('iron_helmet', 1), ('paper', 6),
          ('bucket', 3), ('lava_bucket', 1), ('diamond', 2), ('bundle', 1), ('name_tag[custom_name="fz"]', 1)]
PICKUP, QUICK_MOVE, SWAP, CLONE, THROW, QUICK_CRAFT, PICKUP_ALL = range(7)  # ContainerInput


def give(slot, item, count=1):
    return {'k': 'cmd', 'cmd': f'/item replace entity @s {slot} with {item} {count}', 'at': []}


def block(name, at=TARGET):
    return {'k': 'block', 'block': name, 'at': at}


UNSTACKABLE = ('_bucket', 'shears', 'sword', '_axe', 'pickaxe', '_hoe', 'shovel', 'helmet', 'boots', 'saddle', 'music_disc',
               'harness', 'flint_and_steel', 'potion', 'bed', 'cake', 'enchanted_book', 'writable_book', 'brush', 'shield',
               'shulker_box')


def count_of(rng, item):
    return 1 if '[' in item or item.endswith(UNSTACKABLE) or 'music_disc' in item else rng.choice([1, 2, 16])


def reads(subject, blocks=(TARGET,), drops=(), paths=('Inventory', 'equipment', 'XpLevel')):
    return ([{'k': 'states', 'from': [5, -1, 5], 'to': [9, 3, 9], 'subject': subject}]
            + [{'k': 'read_block', 'at': at, 'subject': subject} for at in blocks]
            + [{'k': 'read_block', 'at': COMPARATOR, 'path': 'OutputSignal', 'subject': f'{subject}>comparator'}]
            + [{'k': 'read_player', 'path': path, 'subject': f'{subject}>player'} for path in paths]
            + [{'k': 'read_near', 'type': kind, 'at': TARGET, 'subject': f'{subject}>{kind}'} for kind in drops])


def bare(name):
    """The block or item without its properties, data and components: what a group is named by."""
    return name.split('[')[0].split('{')[0]


def use(rng, yaw):
    placing = rng.random() < 0.4
    if placing:
        target, items = rng.choice(BASES), PLACED
    else:
        target = rng.choice(sorted(USES))
        items = USES[target] if rng.random() < 0.75 else rng.choice([USES[name] for name in sorted(USES)])
        if target == 'respawn_anchor':
            items = USES[target]  # anything else sets the spawn or blows up
    item = rng.choice(items)
    subject = f'place {bare(item)}' if placing else f'use {bare(target)}'
    steps = [block(target), give('weapon.mainhand', item, count_of(rng, item))]
    if rng.random() < 0.25:  # a creative player keeps the item
        steps.insert(0, {'k': 'cmd', 'cmd': '/gamemode creative @s', 'at': []})
    steps += [{'k': 'tick', 'n': 3}, {'k': 'sync'}]
    face, cursor = rng.choice([UP, FACE[yaw]]), rng.choice(CURSORS)
    drops = ['item'] + ([ENTITY_ITEMS[bare(item)]] if bare(item) in ENTITY_ITEMS else [])
    for _ in range(rng.choice([1, 1, 2, 3])):
        steps.append({'k': 'use', 'at': TARGET, 'face': face, 'cursor': cursor})
    after = reads(subject, drops=drops)
    return steps + after + [{'k': 'tick', 'n': 5}] + after


def broken(rng, yaw):
    target = rng.choice(BROKEN)
    subject = f'break {bare(target)}'
    steps = [block(target), give('weapon.mainhand', rng.choice(TOOLS))]
    if rng.random() < 0.15:
        steps.insert(0, {'k': 'cmd', 'cmd': '/gamemode creative @s', 'at': []})
    steps += [{'k': 'tick', 'n': 3}, {'k': 'sync'}, {'k': 'break', 'at': TARGET}]
    after = reads(subject, drops=['item', 'experience_orb'])
    return steps + after + [{'k': 'tick', 'n': 3}] + after


def interact(rng, yaw):
    kind = rng.choice(sorted(INTERACT))
    nbt, items = INTERACT[kind]
    item = rng.choice(items + [NAMED, 'lead', 'stone'])
    subject = f'interact {kind}'
    nbt = dict(nbt)
    if 'minecart' not in kind and kind != 'armor_stand':
        nbt.update(NoAI='1b', PersistenceRequired='1b')
        if rng.random() < 0.2 and kind not in NEVER_YOUNG:
            nbt['Age'] = '-24000'
    steps = [{'k': 'summon', 'type': kind, 'at': [7.5, 0, 7.5], 'n': 0, 'nbt': nbt},
             give('weapon.mainhand', item, count_of(rng, item)),
             {'k': 'tick', 'n': 2}, {'k': 'sync'}]
    where = [0.0, rng.choice([0.1, 0.9, 1.5, 1.8]), 0.0]
    steps += [{'k': 'interact', 'n': 0, 'at': where}] * rng.choice([1, 1, 2])
    after = [{'k': 'read_entity', 'n': 0, 'subject': subject}] + reads(subject, blocks=(), drops=['item'])
    return steps + after + [{'k': 'tick', 'n': 1}] + after


def drag(mode, over):
    """The packets of one drag over the slots `over`: its start, each slot, its end. `mode` 0 splits, 1 puts one down."""
    packets = [(-999, mode * 4)] + [(at, mode * 4 + 1) for at in over] + [(-999, mode * 4 + 2)]
    return [{'k': 'click', 'slot': at, 'button': button, 'input': QUICK_CRAFT} for at, button in packets]


def click(rng, own):
    """One click, or the packets of one drag, in a menu with `own` slots before the player's 36."""
    slots = own + 36
    # The filled slots are the first few of the menu, and the player's hotbar at the end.
    slot = rng.choice([rng.randrange(own), rng.randrange(own), own + 27 + rng.randrange(4), rng.randrange(slots)])
    kind = rng.choice([PICKUP] * 5 + [QUICK_MOVE] * 4 + [SWAP] * 2 + [THROW, QUICK_CRAFT, PICKUP_ALL, CLONE])
    if kind == PICKUP and rng.random() < 0.1:
        slot = -999  # outside the window: the cursor's stack is thrown
    if kind == QUICK_CRAFT:
        mode = rng.choice([0, 1])
        over = sorted(rng.sample(range(slots), rng.randint(2, 4)))
        return drag(mode, over)
    button = {SWAP: rng.choice([0, 1, 2, 8, 40]), CLONE: 2, PICKUP_ALL: 0, QUICK_MOVE: 0}.get(kind, rng.choice([0, 1]))
    return [{'k': 'click', 'slot': slot, 'button': button, 'input': kind}]


def menu(rng, yaw):
    kind = rng.choice(sorted(MENUS))
    own = MENUS[kind]
    subject = f'menu {kind}'
    steps = [block(kind)]
    if kind in HOLDS_ITEMS:
        for slot in sorted(rng.sample(range(min(own, 9)), min(own, rng.randint(1, 3)))):
            item, count = rng.choice(STACKS)
            steps.append({'k': 'cmd', 'at': [TARGET], 'cmd': f'/item replace block {{0}} container.{slot} with {item} {count}'})
    for slot in range(1, 1 + rng.randint(1, 3)):
        steps.append(give(f'hotbar.{slot}', *rng.choice(STACKS)))
    if rng.random() < 0.3:
        steps.append({'k': 'cmd', 'cmd': '/experience set @s 30 levels', 'at': []})
    if rng.random() < 0.2:
        steps.insert(0, {'k': 'cmd', 'cmd': '/gamemode creative @s', 'at': []})
    steps += [{'k': 'tick', 'n': 3}, {'k': 'sync'}, {'k': 'use', 'at': TARGET, 'face': UP, 'cursor': CURSORS[0]}]
    for _ in range(rng.randint(1, 5)):
        steps += click(rng, own)
    blocks = (TARGET,) if kind in HOLDS_ITEMS else ()
    after = reads(subject, blocks, ['item'], ('Inventory', 'equipment', 'XpLevel') + (('EnderItems',) if kind == 'ender_chest' else ()))
    return steps + [{'k': 'close'}] + after + [{'k': 'tick', 'n': 4}] + after


def player(rng, seed):
    """One player action or a few on one block or entity, then everything they can change."""
    at, yaw = rng.choice(STANDS)
    kind = rng.choice([use, use, use, broken, interact, menu, menu])
    steps = kind(rng, yaw)
    if kind is not interact:
        steps.insert(1, {'k': 'block', 'block': 'comparator[facing=west]', 'at': COMPARATOR})
    return {'family': 'player', 'seed': seed, 'player_at': at, 'look': [yaw, 30], 'steps': steps}


# Fixed scenarios that match: one of each action, and #18082's pot with a comparator beside it. `equipment` is left out:
# a player who wears nothing has none, and each read here must find something.
SMOKE = [{'family': 'player', 'seed': seed, 'player_at': [7.5, 0, 4.5], 'look': [0, 30],
          'steps': [step for step in steps if step.get('path') != 'equipment']} for seed, steps in [
    (1, [block('decorated_pot'), {'k': 'block', 'block': 'comparator[facing=west]', 'at': COMPARATOR},
         give('weapon.mainhand', 'stone', 2), {'k': 'tick', 'n': 3}, {'k': 'sync'},
         {'k': 'use', 'at': TARGET, 'face': UP, 'cursor': CURSORS[0]}, {'k': 'tick', 'n': 5}, *reads('use decorated_pot')]),
    (2, [block('stone'), {'k': 'block', 'block': 'comparator[facing=west]', 'at': COMPARATOR},
         give('weapon.mainhand', 'oak_stairs', 2), {'k': 'sync'},
         {'k': 'use', 'at': TARGET, 'face': NORTH, 'cursor': [0.5, 0.8, 0.0]}, *reads('place oak_stairs', ())]),
    (3, [block('diamond_ore'), {'k': 'block', 'block': 'comparator[facing=west]', 'at': COMPARATOR},
         give('weapon.mainhand', 'diamond_pickaxe' + SILK), {'k': 'sync'}, {'k': 'break', 'at': TARGET},
         *reads('break diamond_ore', (), ['item'])]),
    (4, [{'k': 'summon', 'type': 'sheep', 'at': [7.5, 0, 7.5], 'n': 0, 'nbt': {'NoAI': '1b', 'PersistenceRequired': '1b'}},
         give('weapon.mainhand', 'red_dye', 2), {'k': 'tick', 'n': 2}, {'k': 'sync'},
         {'k': 'interact', 'n': 0, 'at': [0.0, 0.9, 0.0]}, {'k': 'read_entity', 'n': 0, 'subject': 'interact sheep'},
         {'k': 'read_player', 'path': 'Inventory', 'subject': 'interact sheep>player'}]),
    (5, [block('chest'), {'k': 'block', 'block': 'comparator[facing=west]', 'at': COMPARATOR},
         give('hotbar.1', 'stone', 64), give('hotbar.2', 'egg', 16), {'k': 'tick', 'n': 3}, {'k': 'sync'},
         {'k': 'use', 'at': TARGET, 'face': UP, 'cursor': CURSORS[0]}, {'k': 'click', 'slot': 55, 'button': 0, 'input': QUICK_MOVE},
         {'k': 'click', 'slot': 56, 'button': 1, 'input': PICKUP}, {'k': 'click', 'slot': 4, 'button': 0, 'input': PICKUP},
         {'k': 'close'}, {'k': 'tick', 'n': 4}, *reads('menu chest')]),
    # A left drag of 64 over three slots leaves 21 in each and 1 on the cursor, which the last click puts down.
    (6, [block('chest'), {'k': 'block', 'block': 'comparator[facing=west]', 'at': COMPARATOR},
         give('hotbar.1', 'stone', 64), {'k': 'tick', 'n': 3}, {'k': 'sync'},
         {'k': 'use', 'at': TARGET, 'face': UP, 'cursor': CURSORS[0]}, {'k': 'click', 'slot': 55, 'button': 0, 'input': PICKUP},
         *drag(0, [0, 4, 8]), {'k': 'click', 'slot': 13, 'button': 0, 'input': PICKUP},
         {'k': 'close'}, {'k': 'tick', 'n': 4}, *reads('menu chest', paths=())]),
    (7, [block('ender_chest'), give('hotbar.1', 'stone', 7), {'k': 'tick', 'n': 3}, {'k': 'sync'},
         {'k': 'use', 'at': TARGET, 'face': UP, 'cursor': CURSORS[0]}, {'k': 'click', 'slot': 55, 'button': 0, 'input': PICKUP},
         {'k': 'click', 'slot': 5, 'button': 0, 'input': PICKUP}, {'k': 'close'},
         {'k': 'read_player', 'path': 'EnderItems', 'subject': 'menu ender_chest>player'}])]]
