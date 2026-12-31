"""`mob invulnerable target`: a mob neither hunts nor fights back against an invulnerable mob."""

GROUP = 'mob invulnerable target'


def cases(cmd, setup):
    """`NearestAttackableTargetGoal`, `HurtByTargetGoal` and `TargetGoal.canContinueToUse` end in
    `LivingEntity.canAttack`, which refuses a mob that is `Entity.isInvulnerable` (`canBeSeenAsEnemy`). A wild wolf
    hunts a sheep it sees and fights back against a cow that hurt it. The plain animals are the control: the wolf
    takes them, and drops them once they become invulnerable. The wolf can't walk, so it never reaches them."""
    ops = setup('/tick unfreeze', '/kill @e[type=!player]', '/fill 0 209 0 15 209 15 stone',
                '/fill 0 210 0 15 214 15 air', '/gamemode creative @s', '/tp @s 8.5 230 8.5 0 0')

    def targeted(expected):
        # `on target` runs nothing without a target, so the wolf's target is tagged and looked for.
        return setup('/tag @e remove hunted', '/execute as @e[type=wolf] on target run tag @s add hunted') + [
            cmd(f'/execute {"if" if expected else "unless"} entity @e[type=!wolf,tag=hunted]', expect_result=1)]

    for prey in ('sheep', 'cow'):
        for invulnerable in (0, 1):
            ops += [cmd(f'/summon {prey} 3.5 210 11.5 {{NoAI:1b,Silent:1b,Invulnerable:{invulnerable}b}}',
                        expect_result=1),
                    cmd('/summon wolf 11.5 210 3.5 {Silent:1b,PersistenceRequired:1b,'
                        'attributes:[{id:"minecraft:movement_speed",base:0.0d}]}', expect_result=1),
                    {'op': 'tick', 'n': 2}]
            if prey == 'cow':
                ops.append(cmd('/damage @e[type=wolf,limit=1] 1 minecraft:mob_attack by @e[type=cow,limit=1]',
                               expect_result=1))
            # The hunt starts on a one in five chance, every other tick.
            ops.append({'op': 'tick', 'n': 100 if prey == 'sheep' else 4})
            ops += targeted(not invulnerable)
            if not invulnerable:
                ops += [cmd(f'/data merge entity @e[type={prey},limit=1] {{Invulnerable:1b}}', expect_result=1),
                        {'op': 'tick', 'n': 4}]
                ops += targeted(False)
            ops += setup('/kill @e[type=!player]') + [{'op': 'tick', 'n': 25}]
    return ops + setup('/fill 0 209 0 15 209 15 air')
