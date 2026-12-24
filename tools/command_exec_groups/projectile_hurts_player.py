"""`projectile hurts player`: which entities `entity_hurt_player` sees when a projectile hits (#25237)."""

GROUP = 'projectile hurts player'

SHOOTER = '[I;25237,0,0,1]'
# The projectile, its extra NBT, and whether the husk shot it.
SHOTS = [
    ('arrow', 'crit:1b', True),
    ('arrow', '', False),  # its own cause: `AbstractArrow.onHitEntity`
    ('spectral_arrow', '', True),
    ('trident', '', True),
    ('trident', '', False),
    ('wither_skull', 'dangerous:1b', True),
    ('llama_spit', '', True),
    ('shulker_bullet', '', True),
    ('wind_charge', '', True),
    ('small_fireball', '', True),
    ('fireball', 'ExplosionPower:0b', True),
    # Its burst hurts, not the hit: `FireworkRocketEntity.dealExplosionDamage`. Without an owner:
    # a summoned rocket's mob owner isn't resolved yet.
    ('firework_rocket', 'LifeTime:3,FireworksItem:{id:"minecraft:firework_rocket",count:1,components:'
     '{"minecraft:fireworks":{explosions:[{shape:"small_ball",colors:[I;255]}]}}}', False),
]
# `/damage @s 3 <type> by <projectile> [from <shooter>]`.
COMMANDS = [
    ('snowball', 'generic', False),  # by alone: the projectile is the causing entity too
    ('snowball', 'generic', True),
    ('arrow', 'arrow', False),
    ('arrow', 'arrow', True),
    ('trident', 'trident', False),
    ('firework_rocket', 'fireworks', False),
]
# Every projectile is summoned with the tag; the others are fields of one kind.
NBT = {'tagged': '{Tags:["h25237"]}', 'crit': '{crit:1b}', 'dangerous': '{dangerous:1b}',
       'explosion_power': '{ExplosionPower:0b}', 'life_time': '{LifeTime:3}'}
KINDS = sorted({shot[0] for shot in SHOTS} | {command[0] for command in COMMANDS} | {'husk'})


def advancements():
    def hurt(source):
        return {'criteria': {'hit': {'trigger': 'minecraft:entity_hurt_player',
                                     'conditions': {'damage': {'type': source}}}}}

    def is_kind(kind):
        return {'minecraft:entity_type': f'minecraft:{kind}'}
    found = {'h25237:is_direct': hurt({'is_direct': True}), 'h25237:not_direct': hurt({'is_direct': False}),
             **{f'h25237:nbt_{name}': hurt({'direct_entity': {'minecraft:nbt': nbt}}) for name, nbt in NBT.items()}}
    for kind in KINDS:
        found[f'h25237:direct_{kind}'] = hurt({'direct_entity': is_kind(kind)})
        found[f'h25237:source_{kind}'] = hurt({'source_entity': is_kind(kind)})
    return found


def cases(cmd, setup):
    """`DamageSourcePredicate.matches` tests `getDirectEntity`, `getEntity` and `isDirect`. Every advancement is
    asked after every hit, so a wrong extra match shows as well as a missing one. The melee hit is the control."""
    ops = setup('/tick unfreeze', '/kill @e[type=!player]', '/fill 0 209 0 15 209 15 stone', '/fill 0 210 0 15 214 15 air',
                '/gamemode survival @s',
                '/summon minecraft:husk 13.5 210 13.5 {NoAI:1b,Silent:1b,Invulnerable:1b,PersistenceRequired:1b,'
                f'UUID:{SHOOTER}}}')

    def ready():
        # Absorption takes the damage: the oracle's player has no client to tick a healing effect.
        return setup('/tp @s 8.5 210 8.5 0 0', '/effect clear @s',
                     '/effect give @s minecraft:absorption infinite 100 true',
                     '/advancement revoke @s everything') + [{'op': 'tick', 'n': 2}]

    def ask(*expected):
        out = [cmd(f'/execute if entity @s[advancements={{h25237:{name}=true}}]', expect_result=1) for name in expected]
        out += [cmd(f'/execute if entity @s[advancements={{{name}=true}}]') for name in sorted(advancements())]
        # Past the hurt cooldown, and a fireball's five seconds of fire.
        return out + setup('/kill @e[type=!player,type=!husk]') + [{'op': 'tick', 'n': 130}]
    ops += ready() + [cmd('/damage @s 3 minecraft:mob_attack by @e[type=husk,limit=1]'), {'op': 'tick', 'n': 1}]
    ops += ask('direct_husk')
    for kind, damage_type, shot in COMMANDS:
        cause = ' from @e[type=husk,limit=1]' if shot else ''
        ops += ready() + setup(f'/summon minecraft:{kind} 8.5 213 3.5 {{NoGravity:1b,LifeTime:200,Tags:["h25237"]}}')
        ops += [cmd(f'/damage @s 3 minecraft:{damage_type} by @e[type=minecraft:{kind},limit=1]{cause}'),
                {'op': 'tick', 'n': 1}]
        ops += ask(f'direct_{kind}', 'nbt_tagged')
    for kind, nbt, owned in SHOTS:
        extra = ''.join(f',{part}' for part in (nbt, f'Owner:{SHOOTER}' if owned else '') if part)
        ops += ready() + [cmd(f'/summon minecraft:{kind} 5.5 211 8.5 {{Motion:[1.0d,0.0d,0.0d],Tags:["h25237"]{extra}}}'),
                          {'op': 'tick', 'n': 6}]
        ops += ask(f'direct_{kind}', 'nbt_tagged')
    return ops + setup('/kill @e[type=!player]', '/effect clear @s', '/gamemode creative @s', '/fill 0 209 0 15 209 15 air')
