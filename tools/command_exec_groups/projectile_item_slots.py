"""`projectile item slots`: /item, /loot replace and execute if items reach the item an arrow, trident or fireball holds."""

GROUP = 'projectile item slots'


def cases(cmd, setup):
    """`AbstractArrow.getSlot(0)` reads and sets the pickup stack, `Fireball.getSlot(0)` the item it is drawn as.
    An empty stack puts the entity type's own item back. Other projectiles have no slot."""
    def one(kind):
        return f'@e[type=minecraft:{kind},tag=slots,limit=1]'

    ops = [cmd('/tick freeze')]
    held = {'arrow': 'arrow', 'spectral_arrow': 'spectral_arrow', 'trident': 'trident',
            'small_fireball': 'fire_charge', 'fireball': 'fire_charge'}
    for kind, default in held.items():
        target, key = one(kind), 'Item' if 'fireball' in kind else 'item'
        ops += [cmd(f'/summon minecraft:{kind} 4.5 210 4.5 {{Tags:["slots"],NoGravity:1b}}', expect_result=1),
                cmd(f'/execute if items entity {target} contents minecraft:{default}', expect_result=1),
                cmd(f'/execute unless items entity {target} contents minecraft:stone', expect_result=1)]
        # A fireball keeps one of the stack, an arrow and a trident all of it.
        kept = 1 if 'fireball' in kind else None
        for slot, item, count in (('contents', 'diamond', 3), ('container.0', 'stick', 1), ('hotbar.0', 'apple', 2),
                                  ('container.*', 'tipped_arrow[potion_contents="poison"]', 4)):
            ops += [cmd(f'/item replace entity {target} {slot} with minecraft:{item} {count}', expect_result=1),
                    cmd(f'/execute if items entity {target} contents minecraft:{item.split("[")[0]}',
                        expect_result=kept or count),
                    cmd(f'/data get entity {target} {key}')]
        ops += [cmd(f'/item modify entity {target} contents {{type:"minecraft:set_name",name:"Named"}}', expect_result=1),
                cmd(f'/data get entity {target} {key}'),
                cmd(f'/loot replace entity {target} contents loot {{pools:[{{rolls:1,entries:'
                    '[{type:"minecraft:item",name:"minecraft:emerald"}]}]}', expect_result=1),
                cmd(f'/item replace entity @s weapon.mainhand from entity {target} contents', expect_result=1),
                cmd('/clear @s minecraft:emerald', expect_result=1),
                # The entity type stays, whatever item it holds.
                cmd(f'/item replace entity {target} contents with minecraft:bow', expect_result=1),
                cmd(f'/execute if entity {target}', expect_result=1),
                cmd(f'/item replace entity {target} contents with minecraft:air', expect_result=1),
                cmd(f'/execute if items entity {target} contents minecraft:{default}', expect_result=1),
                cmd(f'/data get entity {target} {key}'),
                cmd(f'/item replace entity {target} container.1 with minecraft:stone'),
                cmd(f'/item replace entity {target} weapon.mainhand with minecraft:stone')]
    for kind in ('snowball', 'dragon_fireball', 'wither_skull', 'wind_charge'):
        ops += [cmd(f'/summon minecraft:{kind} 4.5 210 4.5 {{Tags:["slots"],NoGravity:1b}}', expect_result=1),
                cmd(f'/item replace entity {one(kind)} contents with minecraft:stone'),
                cmd(f'/execute unless items entity {one(kind)} contents *', expect_result=1)]
    ops += [cmd('/tick unfreeze'), *setup('/kill @e[tag=slots]')]
    # `AbstractArrow.tryPickup` offers a copy of the stack and `Inventory.add` is false when some of it is left: the
    # player keeps the two that fit, and the arrow all five.
    ops += setup('/gamemode survival @s', '/setblock 6 203 6 minecraft:stone', '/tp @s 6.5 204 6.5', '/clear @s',
                 *(f'/item replace entity @s container.{slot} with minecraft:stone 64' for slot in range(1, 36)),
                 '/item replace entity @s container.0 with minecraft:arrow 62')
    ops += [cmd('/summon minecraft:arrow 6.5 203.98 6.5 {Tags:["slots"],pickup:1b,inGround:1b,'
                'inBlockState:{Name:"minecraft:stone"}}', expect_result=1),
            cmd(f'/item replace entity {one("arrow")} contents with minecraft:arrow 5', expect_result=1),
            {'op': 'player_loop', 'label': 'five arrows and room for two', 'n': 3},
            cmd('/clear @s minecraft:arrow 0', expect_result=64),
            cmd(f'/execute if items entity {one("arrow")} contents minecraft:arrow', expect_result=5)]
    return ops + setup('/kill @e[tag=slots]', '/clear @s', '/gamemode creative @s')
