"""`baby piglin and hoglin target`: which of them go for a player (#29150, #29161)."""

GROUP = 'baby piglin and hoglin target'

# None of them walks, so none reaches the player; the sensors run every 20 ticks.
_STILL = ('PersistenceRequired:1b,Silent:1b,IsImmuneToZombification:1b,'
          'attributes:[{id:"minecraft:movement_speed",base:0.0d}]')


def cases(cmd, setup):
    """`HoglinAi.findNearestValidAttackTarget` has no age test, so a baby hoglin hunts a player it sees too. A hit
    piglin calls its `NEARBY_ADULT_PIGLINS` (`PiglinAi.broadcastAngerTarget`), so a baby beside it stays out of the
    fight. The gold boots keep the piglins calm until the hit. A baby hoglin hits for half a point
    (`Hoglin.ageBoundaryReached`, which `setAge` runs when it is loaded)."""
    ops = setup('/tick unfreeze', '/kill @e[type=!player]', '/difficulty normal', '/gamerule spawn_mobs false',
                '/fill 0 209 0 15 209 15 stone', '/fill 0 210 0 15 214 15 air', '/gamemode survival @s',
                '/tp @s 8.5 210 8.5 0 0', '/item replace entity @s armor.feet with minecraft:golden_boots')

    def hunts_player(mob, expected):
        # `on target` runs nothing without a target.
        return setup('/tag @s remove hunted', f'/execute as @e[tag={mob}] on target run tag @s add hunted') + [
            cmd(f'/execute {"if" if expected else "unless"} entity @s[tag=hunted]', expect_result=1)]

    for age in (0, -24000):
        ops += [cmd(f'/summon hoglin 3.5 210 3.5 {{Tags:["hoglin"],Age:{age},{_STILL}}}', expect_result=1),
                cmd('/attribute @e[tag=hoglin,limit=1] minecraft:attack_damage get 10', expect_result=5 if age else 60),
                {'op': 'tick', 'n': 45}, *hunts_player('hoglin', True),
                *setup('/tp @e[type=hoglin] 6 -400 6', '/kill @e[type=hoglin]'), {'op': 'tick', 'n': 2}]
    for name, baby, x in (('hit', 0, 3), ('called', 0, 5), ('baby', 1, 7)):
        ops.append(cmd(f'/summon piglin {x}.5 210 2.5 {{Tags:["{name}"],IsBaby:{baby}b,{_STILL}}}', expect_result=1))
    ops.append({'op': 'tick', 'n': 45})
    for name in ('hit', 'called', 'baby'):
        ops += hunts_player(name, False)
    ops += [cmd('/damage @e[tag=hit,limit=1] 1 minecraft:player_attack by @s', expect_result=1), {'op': 'tick', 'n': 4}]
    for name, expected in (('hit', True), ('called', True), ('baby', False)):
        ops += hunts_player(name, expected)
    return ops + setup('/kill @e[type=!player]', '/tag @s remove hunted', '/clear @s', '/gamemode creative @s',
                       '/fill 0 209 0 15 209 15 air')
