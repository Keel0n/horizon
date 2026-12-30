"""`vehicle item type`: a used boat or minecart item places the type its `entity_data` names (#28183)."""

GROUP = 'vehicle item type'


def cases(cmd, setup):
    """`BoatItem.getBoat` and `AbstractMinecart.createMinecart` make `TypedEntityData.getType` of the stack: another
    vehicle of their kind, or nothing when the component was removed or names a type that is none of theirs."""
    x0, y, z0 = 9280, 250, 2464
    vehicles = f'x={x0},y={y - 1},z={z0},dx=15,dy=4,dz=15'
    kinds = ('minecart', 'tnt_minecart', 'chest_minecart', 'oak_boat', 'cherry_boat', 'oak_chest_boat')

    def placed():
        found = [cmd(f'/execute if entity @e[type=minecraft:{kind},{vehicles}]') for kind in kinds]
        return found + setup(*(f'/kill @e[type=minecraft:{kind},{vehicles}]' for kind in kinds))

    ops = [cmd(f'/forceload add {x0} {z0}', False), {'op': 'wait_chunks', 'chunks': [[x0 >> 4, z0 >> 4]]},
           cmd(f'/fill {x0} {y - 1} {z0} {x0 + 15} {y - 1} {z0 + 15} stone', expect_result=256),
           cmd(f'/setblock {x0 + 4} {y} {z0 + 7} rail', expect_result=1)]
    ops += setup('/gamemode creative', f'/tp @s {x0 + 4.5} {y} {z0 + 3.5} 0 0')
    ops.append({'op': 'settle'})
    for item in ('minecart', 'minecart[entity_data={id:"minecraft:tnt_minecart"}]',
                 'tnt_minecart[entity_data={id:"minecraft:chest_minecart"}]',
                 'minecart[entity_data={id:"minecraft:oak_boat"}]', 'minecart[!entity_data]'):
        ops += setup(f'/item replace entity @s weapon.mainhand with minecraft:{item}')
        ops.append({'op': 'use_block', 'pos': [x0 + 4, y, z0 + 7], 'face': 1})
        ops += placed()
    # A boat, used looking down ahead at the floor (BoatItem refuses a spot that overlaps the player).
    ops += setup(f'/setblock {x0 + 4} {y} {z0 + 7} air', f'/tp @s {x0 + 4.5} {y} {z0 + 3.5} 0 45')
    for n, item in enumerate(('oak_boat', 'oak_boat[entity_data={id:"minecraft:cherry_boat"}]',
                              'cherry_boat[entity_data={id:"minecraft:oak_chest_boat"}]',
                              'oak_boat[entity_data={id:"minecraft:minecart"}]', 'oak_boat[!entity_data]'), 1):
        ops += setup(f'/item replace entity @s weapon.mainhand with minecraft:{item}')
        ops.append({'op': 'use_item', 'sequence': n, 'yaw': 0.0, 'pitch': 45.0})
        ops += placed()
    return ops + setup('/item replace entity @s weapon.mainhand with minecraft:air', '/tp @s 8.5 230 8.5 0 0',
                       f'/fill {x0} {y - 1} {z0} {x0 + 15} {y + 2} {z0 + 15} air',
                       '/gamemode survival', f'/forceload remove {x0} {z0}')
