"""`execute on origin`, `target` and `attacker` from the entities that keep a player or an
owner as a UUID: `TraceableEntity.getOwner` of a trident, a rocket, a primed TNT, evoker fangs
and a cloud, and `Interaction.getTarget` and `getLastAttacker`."""

GROUP = 'execute on stored owners'

PIG, STAND, MARKER, NOBODY = '[I;28137,0,0,1]', '[I;28137,0,0,2]', '[I;28137,0,0,3]', '[I;28137,0,0,9]'


def cases(cmd, setup):
    x, y, z = 6900, 200, 6900
    at = f'{x} {y} {z}'
    ops = [*setup(f'/forceload add {x} {z}'),
           {'op': 'wait_chunks', 'chunks': [[x >> 4, z >> 4]]},
           *setup('/scoreboard objectives add stored_owner dummy', '/tick freeze',
                  f'/summon pig {at} {{Tags:["stored_owner"],UUID:{PIG},NoAI:1b,NoGravity:1b}}',
                  f'/summon armor_stand {at} {{Tags:["stored_owner"],UUID:{STAND},NoGravity:1b}}',
                  f'/summon marker {at} {{Tags:["stored_owner"],UUID:{MARKER}}}')]

    def reached(relation, expected):
        return [*setup('/scoreboard players set #found stored_owner 0'),
                cmd(f'/execute as @e[tag=stored_probe] on {relation} run '
                    'scoreboard players add #found stored_owner 1'),
                cmd('/scoreboard players get #found stored_owner', expect_result=expected)]

    # A projectile's owner is any entity, the others' a living one.
    for kind, key, extra, marker in (('trident', 'Owner', '', 1),
                                     ('firework_rocket', 'Owner', ',LifeTime:1000', 1),
                                     ('tnt', 'owner', ',fuse:1000s', 0),
                                     ('evoker_fangs', 'Owner', ',Warmup:1000', 0),
                                     ('area_effect_cloud', 'Owner', ',Duration:1000', 0)):
        for owner, expected in ((PIG, 1), (STAND, 1), (MARKER, marker), (NOBODY, 0), (None, 0)):
            saved = f',{key}:{owner}' if owner else ''
            ops += [*setup(f'/summon {kind} {at} {{Tags:["stored_probe"],NoGravity:1b{extra}{saved}}}'),
                    *reached('origin', expected),
                    *setup('/kill @e[tag=stored_probe]')]
    # An interaction finds players only.
    for player, expected in (('@s', 1), (PIG, 0), (None, 0)):
        ops += setup(f'/summon interaction {at} {{Tags:["stored_probe"]}}')
        if player:
            source = f'from entity {player} UUID' if player == '@s' else f'value {player}'
            ops += setup('/data modify storage horizon:stored_owner action set value {timestamp:0L}',
                         f'/data modify storage horizon:stored_owner action.player set {source}',
                         *(f'/data modify entity @e[tag=stored_probe,limit=1] {key} '
                           'set from storage horizon:stored_owner action' for key in ('interaction', 'attack')))
        for relation in ('target', 'attacker'):
            ops += reached(relation, expected)
        ops += setup('/kill @e[tag=stored_probe]')
    return [*ops, *setup('/kill @e[tag=stored_owner]', '/scoreboard objectives remove stored_owner',
                         '/data remove storage horizon:stored_owner action', '/tick unfreeze',
                         f'/forceload remove {x} {z}')]
